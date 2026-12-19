"""Use the transaction and connection provided by the application's migration entry point."""

from alembic import context

context.configure(connection=context.config.attributes["connection"])
with context.begin_transaction():
    context.run_migrations()
