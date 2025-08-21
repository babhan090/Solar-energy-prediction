from datetime import datetime

def convert_to_minutes(hhmm: str) -> int:
    time_obj = datetime.strptime(hhmm, '%H:%M')
    return time_obj.hour * 60 + time_obj.minute

def validate_timestamp(timestamp: str):
    try:
        time_obj = datetime.strptime(timestamp, "%H:%M")
        if time_obj.hour < 10 or time_obj.hour > 14 or (time_obj.hour == 14 and time_obj.minute > 0):
            raise ValueError
        return time_obj
    except ValueError:
        raise ValueError("Invalid timestamp. Please enter a time between 10:00 and 14:00 (HH:MM).")
