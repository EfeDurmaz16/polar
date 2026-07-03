import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import cast

import pytest
import pytest_asyncio
from pytest_mock import MockerFixture
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.ext.asyncio import AsyncSession as SQLAlchemyAsyncSession

from polar.config import settings
from polar.kit.db.postgres import AsyncSession, create_async_engine
from polar.models import (
    Account,
    Organization,
    User,
    UserOrganization,
    WebhookEndpoint,
    WebhookEvent,
)
from polar.models.user_organization import OrganizationRole
from polar.models.webhook_endpoint import WebhookEventType
from polar.webhook.service import webhook as webhook_service
from tests.fixtures.database import get_database_url, save_fixture_factory
from tests.fixtures.random_objects import (
    create_account,
    create_organization,
    create_user,
    create_webhook_endpoint,
)


def _session(connection: AsyncConnection) -> AsyncSession:
    return cast(
        AsyncSession,
        SQLAlchemyAsyncSession(bind=connection, expire_on_commit=False),
    )


@pytest.mark.asyncio
class TestOnEventFailedConcurrency:
    """
    Concurrency tests run on dedicated connections with committed rows, since
    two transactions can only contend on data both of them can see.
    """

    @pytest_asyncio.fixture
    async def engine(self, worker_id: str) -> AsyncIterator[AsyncEngine]:
        engine = create_async_engine(
            dsn=get_database_url(worker_id),
            application_name=f"test_webhook_locking_{worker_id}",
            pool_size=4,
            pool_recycle=settings.DATABASE_POOL_RECYCLE_SECONDS,
        )
        yield engine
        await engine.dispose()

    @pytest_asyncio.fixture
    async def committed_failure_streak(
        self, mocker: MockerFixture, engine: AsyncEngine
    ) -> AsyncIterator[uuid.UUID]:
        mocker.patch.object(settings, "WEBHOOK_FAILURE_THRESHOLD", 2)

        async with engine.connect() as connection:
            session = _session(connection)
            save_fixture = save_fixture_factory(session)
            user = await create_user(save_fixture)
            account = await create_account(save_fixture, user)
            organization = await create_organization(save_fixture, account)
            user_organization = UserOrganization(
                user=user, organization=organization, role=OrganizationRole.owner
            )
            await save_fixture(user_organization)
            endpoint = await create_webhook_endpoint(
                save_fixture, organization=organization
            )
            events = []
            for _ in range(settings.WEBHOOK_FAILURE_THRESHOLD):
                event = WebhookEvent(
                    webhook_endpoint_id=endpoint.id,
                    type=WebhookEventType.customer_created,
                    payload='{"foo":"bar"}',
                    succeeded=False,
                )
                await save_fixture(event)
                events.append(event)
            await session.commit()
            event_ids = [event.id for event in events]

        yield event_ids[-1]

        async with engine.connect() as connection:
            session = _session(connection)
            await session.execute(
                delete(WebhookEvent).where(WebhookEvent.id.in_(event_ids))
            )
            await session.execute(
                delete(WebhookEndpoint).where(WebhookEndpoint.id == endpoint.id)
            )
            await session.execute(
                delete(UserOrganization).where(
                    UserOrganization.user_id == user.id,
                    UserOrganization.organization_id == organization.id,
                )
            )
            await session.execute(
                delete(Organization).where(Organization.id == organization.id)
            )
            await session.execute(delete(Account).where(Account.id == account.id))
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()

    async def test_sends_disabled_email_only_once(
        self,
        mocker: MockerFixture,
        engine: AsyncEngine,
        committed_failure_streak: uuid.UUID,
    ) -> None:
        event_id = committed_failure_streak
        enqueue_email_mock = mocker.patch(
            "polar.webhook.service.enqueue_email_template"
        )

        async with (
            engine.connect() as connection_a,
            engine.connect() as connection_b,
        ):
            transaction_a = await connection_a.begin()
            transaction_b = await connection_b.begin()
            session_a = _session(connection_a)
            session_b = _session(connection_b)

            # First handler crosses the threshold, disables the endpoint and
            # notifies. Its transaction stays open, so it still holds the
            # endpoint row lock.
            await webhook_service.on_event_failed(session_a, event_id)
            assert enqueue_email_mock.call_count == 1

            # Second concurrent handler blocks on the endpoint row lock.
            handler_b = asyncio.create_task(
                webhook_service.on_event_failed(session_b, event_id)
            )
            await asyncio.sleep(0.2)
            assert not handler_b.done()

            # Once the first transaction commits, the second handler must
            # observe the disabled endpoint and return without notifying.
            await transaction_a.commit()
            await handler_b
            await transaction_b.rollback()

        assert enqueue_email_mock.call_count == 1
