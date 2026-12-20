"""A small Northwind-like database for tests, so tests never depend on (or touch) the real DB."""

import sqlite3

import pytest

SCHEMA = """
CREATE TABLE Customers (CustomerID TEXT PRIMARY KEY, CompanyName TEXT NOT NULL, Country TEXT);
CREATE TABLE Orders (
    OrderID INTEGER PRIMARY KEY,
    CustomerID TEXT REFERENCES Customers(CustomerID),
    OrderDate TEXT
);
CREATE TABLE "Order Details" (
    OrderID INTEGER REFERENCES Orders(OrderID),
    ProductID INTEGER,
    UnitPrice REAL,
    Quantity INTEGER,
    PRIMARY KEY (OrderID, ProductID)
);
CREATE TABLE Categories (CategoryID INTEGER PRIMARY KEY, CategoryName TEXT, Picture BLOB);
CREATE VIEW CustomerCountries AS SELECT DISTINCT Country FROM Customers;
"""


@pytest.fixture
def fixture_db(tmp_path, monkeypatch):
    """Create the test DB and point NORTHWIND_DB at it. Returns its path."""
    path = tmp_path / "test northwind.db"  # a space in the path, like real Windows folders
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT INTO Customers VALUES (?, ?, ?)",
        [("ALFKI", "Alfreds Futterkiste", "Germany"), ("DROPS", "Drop Shop", "USA")],
    )
    # 60 orders, so a SELECT * is truncated at 50 rows.
    conn.executemany(
        "INSERT INTO Orders VALUES (?, ?, ?)",
        [(i, "ALFKI" if i % 2 else "DROPS", f"2023-01-{(i % 28) + 1:02d}") for i in range(1, 61)],
    )
    conn.executemany(
        'INSERT INTO "Order Details" VALUES (?, ?, ?, ?)',
        [(1, 10, 5.0, 3), (2, 11, 7.5, 2)],
    )
    conn.execute("INSERT INTO Categories VALUES (1, 'Beverages', ?)", (b"\x00\x01\x02\x03",))
    conn.commit()
    conn.close()
    monkeypatch.setenv("NORTHWIND_DB", str(path))
    return path
