"""Prints the SQL the library generates. Pass a URL to also run it:

    python examples/quickstart.py                      # offline, prints SQL only
    python examples/quickstart.py http://default:@localhost:8123/default
"""
import datetime as dt
import sys

from clickhouse_qdk import Client, Column, Index, ReplacingMergeTree, Schema, Table, fn, select, types as t

schema = Schema()


class User(Table, schema=schema, name="qdk_demo_users", engine=ReplacingMergeTree("updated_at"), order_by=["id"],
           partition_by=["toYYYYMM(created_at)"], indexes=[Index("idx_email", "email", "bloom_filter(0.01)", 4)]):
    id = Column(t.UInt64)
    email = Column(t.String, low_cardinality=True)
    created_at = Column(t.DateTime, default=fn.now())
    updated_at = Column(t.DateTime, default=fn.now())


query = (User.select(User.id, fn.count().alias("n"))
         .where(User.email.like("%@example.com"), User.id > 10)
         .group_by(User.id).order_by(User.id.desc()).limit(50))

for sql in schema.ddl():
    print(sql, end=";\n\n")
print(query)

if len(sys.argv) > 1:
    with Client.from_url(sys.argv[1]) as client:
        schema.create_all(client)
        now = dt.datetime.utcnow()
        client.insert(User, [{"id": 11, "email": "a@example.com", "created_at": now, "updated_at": now}])
        print(client.execute(query).dicts())
        print(client.execute(select(fn.count()).from_(User)).scalar())
        client.execute(f"DROP TABLE IF EXISTS {User.__table__.name}")
