import re


def clean_text(text):
    """Lowercase, remove URLs, the 'Reuters' source tag and non-letters."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Real news in the ISOT dataset almost always contains "Reuters".
    # Removing it stops the model from "cheating" on this one word.
    text = re.sub(r"\breuters\b", " ", text)
    text = re.sub(r"[’']", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
