import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from datetime import timedelta
from decimal import Decimal
from typing import cast

import pytest
import pytest_asyncio
from pytest_mock import MockerFixture
from sqlalchemy import delete, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.ext.asyncio import AsyncSession as SQLAlchemyAsyncSession

from polar.config import settings
from polar.customer_meter.repository import CustomerMeterRepository
from polar.kit.db.locking import is_lock_not_available_error
from polar.kit.db.postgres import AsyncSession, create_async_engine
from polar.models import Account, Customer, CustomerMeter, Meter, Organization, User
from tests.fixtures.database import get_database_url, save_fixture_factory
from tests.fixtures.random_objects import (
    create_account,
    create_customer,
    create_meter,
    create_organization,
    create_user,
)


def _session(connection: AsyncConnection) -> AsyncSession:
    return cast(
        AsyncSession,
        SQLAlchemyAsyncSession(bind=connection, expire_on_commit=False),
    )


@pytest.mark.asyncio
class TestGetByCustomerAndMeterForUpdate:
    """
    Locking tests run on dedicated connections with committed rows, since two
    transactions can only contend on data both of them can see.
    """

    @pytest_asyncio.fixture
    async def engine(self, worker_id: str) -> AsyncIterator[AsyncEngine]:
        engine = create_async_engine(
            dsn=get_database_url(worker_id),
            application_name=f"test_locking_{worker_id}",
            pool_size=4,
            pool_recycle=settings.DATABASE_POOL_RECYCLE_SECONDS,
        )
        yield engine
        await engine.dispose()

    @pytest_asyncio.fixture
    async def committed_customer_meter(
        self, engine: AsyncEngine
    ) -> AsyncIterator[tuple[uuid.UUID, uuid.UUID, uuid.UUID]]:
        async with engine.connect() as connection:
            session = _session(connection)
            save_fixture = save_fixture_factory(session)
            user = await create_user(save_fixture)
            account = await create_account(save_fixture, user)
            organization = await create_organization(save_fixture, account)
            customer = await create_customer(
                save_fixture,
                organization=organization,
                email=f"{uuid.uuid4()}@example.com",
                stripe_customer_id=None,
            )
            meter = await create_meter(
                save_fixture, organization=organization, id=uuid.uuid4()
            )
            customer_meter = CustomerMeter(
                customer=customer,
                meter=meter,
                consumed_units=Decimal(0),
                credited_units=0,
                balance=Decimal(0),
            )
            await save_fixture(customer_meter)
            await session.commit()
            ids = (customer_meter.id, customer.id, meter.id)

        yield ids

        async with engine.connect() as connection:
            session = _session(connection)
            await session.execute(
                delete(CustomerMeter).where(CustomerMeter.id == ids[0])
            )
            await session.execute(delete(Meter).where(Meter.id == ids[2]))
            await session.execute(delete(Customer).where(Customer.id == ids[1]))
            await session.execute(
                delete(Organization).where(Organization.id == organization.id)
            )
            await session.execute(delete(Account).where(Account.id == account.id))
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()

    async def _hold_lock(
        self,
        engine: AsyncEngine,
        customer_meter_id: uuid.UUID,
        acquired: asyncio.Event,
        release: asyncio.Event,
    ) -> None:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            await connection.execute(
                text("SELECT id FROM customer_meters WHERE id = :id FOR UPDATE"),
                {"id": customer_meter_id},
            )
            acquired.set()
            await release.wait()
            await transaction.rollback()

    async def test_waits_for_lock_instead_of_failing(
        self,
        engine: AsyncEngine,
        committed_customer_meter: tuple[uuid.UUID, uuid.UUID, uuid.UUID],
    ) -> None:
        customer_meter_id, customer_id, meter_id = committed_customer_meter

        acquired = asyncio.Event()
        release = asyncio.Event()
        holder = asyncio.create_task(
            self._hold_lock(engine, customer_meter_id, acquired, release)
        )
        await acquired.wait()

        async def release_soon() -> None:
            await asyncio.sleep(0.3)
            release.set()

        releaser = asyncio.create_task(release_soon())

        async with engine.connect() as connection:
            transaction = await connection.begin()
            session = _session(connection)
            repository = CustomerMeterRepository.from_session(session)
            start = time.monotonic()
            customer_meter = await repository.get_by_customer_and_meter_for_update(
                customer_id, meter_id
            )
            elapsed = time.monotonic() - start
            await transaction.rollback()

        await asyncio.gather(holder, releaser)

        assert customer_meter is not None
        assert customer_meter.id == customer_meter_id
        assert elapsed >= 0.2

    async def test_raises_lock_not_available_after_timeout(
        self,
        mocker: MockerFixture,
        engine: AsyncEngine,
        committed_customer_meter: tuple[uuid.UUID, uuid.UUID, uuid.UUID],
    ) -> None:
        customer_meter_id, customer_id, meter_id = committed_customer_meter
        mocker.patch.object(
            settings, "CUSTOMER_METER_LOCK_TIMEOUT", timedelta(milliseconds=200)
        )

        acquired = asyncio.Event()
        release = asyncio.Event()
        holder = asyncio.create_task(
            self._hold_lock(engine, customer_meter_id, acquired, release)
        )
        await acquired.wait()

        try:
            async with engine.connect() as connection:
                transaction = await connection.begin()
                session = _session(connection)
                repository = CustomerMeterRepository.from_session(session)
                with pytest.raises(DBAPIError) as exc_info:
                    await repository.get_by_customer_and_meter_for_update(
                        customer_id, meter_id
                    )
                await transaction.rollback()
        finally:
            release.set()
            await holder

        assert is_lock_not_available_error(exc_info.value)
