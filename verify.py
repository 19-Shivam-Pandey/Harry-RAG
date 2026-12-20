import sqlite3

conn = sqlite3.connect("db/books.db")
print("Count:", conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
print("Books:")
for b, n in conn.execute(
    "SELECT book, COUNT(*) FROM chunks GROUP BY book ORDER BY book_index"
):
    print(f"  {b}: {n}")
print("\nSample chunk (id=1):")
print(conn.execute("SELECT text FROM chunks WHERE id=1").fetchone()[0][:400])
conn.close()
