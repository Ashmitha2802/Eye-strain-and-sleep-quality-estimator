import mysql.connector

def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",          # change if different
        password="Anvii@2602",  # MySQL password
        database="sleep_monitor"
    )
