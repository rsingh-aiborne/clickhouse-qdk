# clickhouse-qdk

**A Query Development Kit for ClickHouse.** Build SQL and DDL in Python, run it, get rows back.

It is *not* an ORM: no sessions, no identity map, no change tracking, no model instances, no validation
framework. A table class is a column list that knows how to name its columns and print its `CREATE TABLE`.
Queries are plain immutable builders that compile to SQL text. Zero runtime dependencies.

```python
from clickhouse_qdk import Client, Column, Schema, Table, ReplacingMergeTree, fn, types as t

schema = Schema()

class User(Table, schema=schema, name="users",
           engine=ReplacingMergeTree("updated_at"), order_by=["id"], partition_by=["toYYYYMM(created_at)"]):
    id         = Column(t.UInt64)
    email      = Column(t.String, low_cardinality=True)
    created_at = Column(t.DateTime, default=fn.now())
    updated_at = Column(t.DateTime, default=fn.now())

client = Client.from_url("http://default:@localhost:8123/mydb")
schema.create_all(client)                       # CREATE TABLE IF NOT EXISTS ...
client.insert(User, [{"id": 1, "email": "a@x.com", "created_at": ..., "updated_at": ...}])

q = (User.select(User.id, fn.count().alias("n"))
         .where(User.email.like("%@x.com"), User.id > 10)
         .group_by(User.id).order_by(User.id.desc()).limit(50))
print(q)                                        # SELECT ... (values inlined and escaped)
for row in client.execute(q).dicts():
    ...
```

## Install

```bash
pip install clickhouse-qdk
```

## The 60-second tour

| You want | You write |
|---|---|
| Filter | `.where(User.id == 1, User.email.ilike("%x"), maybe_none_filter)` — `None` entries are skipped |
| OR / NOT | `(a == 1) \| (b == 2)`, `~cond` (never `or`/`and`: expressions have no truth value, by design) |
| Any ClickHouse function | `fn.toStartOfDay(col)`, `fn("quantile(0.9)", x)` (parametric names), `fn.if_(c, 1, 0)` |
| Aggregate `-If` | `fn.sum(x).if_(cond)` → `sumIf(x, cond)` |
| Window | `fn.row_number().over(partition_by=[a], order_by=[b.desc()])` |
| CTE / subquery | `sel.cte("name")`, `sel.subquery("alias")`; the `WITH` clause is added for you |
| Self join | `u2 = User.alias("u2")` (ClickHouse requires aliasing **both** sides: alias the base too) |
| Ad-hoc table, no class | `ev = table("db.events"); select(ev.c.id).from_(ev)` |
| Raw SQL with params | `client.execute("SELECT %(a)s", {"a": "x'y"})` — values are escaped, never concatenated |
| Bulk insert | `client.insert(Table, rows)` streams `JSONEachRow` in chunks |
| Views / swaps / alters | `CreateMaterializedView`, `ExchangeTables`, `RenameTable`, `AlterTable`, `CreateDictionary` |
| JSON text / `JSON` columns | `jfn.string(col, "user", "name")`, `jfn.int(col, "items", -1, "qty")`, `jfn.has/length/type`, `jfn.value(col, "$.a.b")`, `jfn.sub(doc, "user.name", type="String")`, `jfn.all_paths(doc)` — [full list](src/clickhouse_qdk/json_functions.py) |
| Staging / backup copies | `User.variant("_staging", engine="MergeTree()")` |
| Migrations | `schema.migrate(client)` creates missing tables and **adds** missing columns (never drops/modifies); `dry_run=True` returns the SQL |
| Metrics / tracing / audit | `@client.on_query` hook receives sql, duration, attempts, rows, error |

## Design rules

1. **Strings are values in expressions, identifiers in `select/group_by/order_by`.** `fn.concat(col("a"), "-")`
   passes `'-'` as a value; `select("a", "b")` names columns. Use `col()`/`raw()` when you need the other meaning.
2. **No hidden global state.** Tables register in a `Schema` you create and pass explicitly.
3. **Your business rules live outside.** Unknown class keywords (`class T(Table, tenant_column="org_id")`) are
   stored in `T.__table__.meta`; hook them with `schema.on_register(...)`. The library never interprets them.
4. **Dangerous writes need intent.** `Update`/`Delete` without `WHERE` raise unless you call `.all_rows()`.
5. **Fail loudly.** Unsupported Python types raise `CompileError` instead of being silently stringified.
6. **Retries are conservative.** Reads retry on network/timeouts/busy-server errors; syntax, size-limit and write
   failures do not (`retry_writes=True` opts in).

## Transports

| URL | Sync (`Client`) | Async (`AsyncClient`) | Install |
|---|---|---|---|
| `http://user:pw@host:8123/db`, `https://…` | `HttpTransport` (stdlib) | `AsyncHttpTransport` | nothing / `"clickhouse-qdk[aiohttp]"` |
| `grpc://user:pw@host:9100/db`, `grpcs://…` | `GrpcTransport` | `AsyncGrpcTransport` (`grpc.aio`) | `"clickhouse-qdk[grpc]"` (server needs `<grpc_port>`) |

```python
client = Client.from_url("grpc://default:@localhost:9100/mydb")

async with AsyncClient.from_url("grpc://default:@localhost:9100/mydb") as db:
    rows = (await db.execute(select(User.id).from_(User))).dicts()
    await db.insert(User, rows)
```

`AsyncClient` has the same methods as `Client` (`execute`, `scalar`, `insert`, `ping`, `on_query`) with the same
retry rules. A transport is any object with `send(sql, settings, query_id) -> bytes` and `close()` (coroutines for
async), so you can add your own. The `database` and `session_id` settings are honoured by every transport.

## Rewriting queries (policies, tenancy, redirects)

`Select` exposes read-only `source`, `sources()`, `joins`, `ctes` and `conditions`, and
`map_sources(fn)` returns a copy with every FROM/JOIN target replaced by `fn(target)`:

```python
def tenant_only(target):
    if isinstance(target, type) and issubclass(target, Table) and "org_id" in target.__table__.columns:
        return select("*").from_(target).where(target.c.org_id == current_org()).subquery(target.__table__.name)
    return target

safe = query.map_sources(tenant_only)   # also recurse into CTE/Subquery targets if you need to
```

## Status

Alpha (0.2). 55 tests: pure SQL, fake-transport sync and async client tests, SQL executed through `clickhouse-local`, and
**HTTP and gRPC, sync and async, against a live ClickHouse 26.x server** (enable with `QDK_TEST_HTTP_URL` /
`QDK_TEST_GRPC_URL`; they skip when unset). Verified on Python 3.9, 3.10 and 3.12.

## License

MIT
