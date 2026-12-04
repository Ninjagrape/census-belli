import os, sys
from sqlalchemy import create_engine, text
e = create_engine(os.environ["DATABASE_URL"])
try:
    with e.connect() as c:
        res = c.execute(text(sys.argv[1]))
        print(tuple(res.keys()))
        for r in res:
            print(tuple(r))
except Exception as ex:
    print("ERR", str(ex).splitlines()[0])
