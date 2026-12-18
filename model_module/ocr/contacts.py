import re


PHONE = re.compile(
    r"(?<![\w+])(?:\+7|8)[\s-]?"
    r"(?:\(\d{3}\)|\d{3})[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\w)"
)
DOMAIN = r"(?:[a-zа-яё0-9](?:[a-zа-яё0-9-]*[a-zа-яё0-9])?\.)+[a-zа-яё]{2,}\b"
EMAIL = re.compile(r"[\w%+-]+(?:\.[\w%+-]+)*@" + DOMAIN, re.IGNORECASE)
WEBSITE = re.compile(r"(?<![\w@.-])(?:https?://)?" + DOMAIN, re.IGNORECASE)


def contact_type(text):
    if EMAIL.search(text):
        return "email"
    if WEBSITE.search(text):
        return "website"
    if PHONE.search(text):
        return "phone"
    return None
