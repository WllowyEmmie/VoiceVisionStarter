"""Small, offline command set; no shell commands or external services."""
from datetime import datetime
import re


def reply(text):
    words = set(re.findall(r'[a-z]+', text.lower()))
    if not words:
        return 'I did not hear anything. Please try again.'
    if 'time' in words:
        return 'The time is ' + datetime.now().strftime('%I:%M %p').lstrip('0') + '.'
    if words & {'date', 'day'}:
        return 'Today is ' + datetime.now().strftime('%A, %B %d, %Y') + '.'
    if words & {'hello', 'hi', 'hey'}:
        return 'Hello! Voice Vision is listening when you press Enter.'
    return 'Try asking what time it is, asking for the date, or saying hello.'
