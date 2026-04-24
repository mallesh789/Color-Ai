import sqlite3

def check_schema():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    
    print("Tables in database:")
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]
    print(tables)
    
    for table in tables:
        print(f"\nColumns in {table}:")
        cursor.execute(f"PRAGMA table_info({table})")
        columns = [row[1] for row in cursor.fetchall()]
        print(columns)
    
    conn.close()

if __name__ == "__main__":
    check_schema()
