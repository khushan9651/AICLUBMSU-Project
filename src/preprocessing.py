import re

    #Re is the Python regex library. Regex is used in many programs to parse through text and identify patterns for replacing, editing, etc.

def preprocess_text(text):

    text = text.lower()  # Convert text to lowercase

    # Remove HTML tags

    text = re.sub(r"<.*?>", "", text)

    # Remove links from text

    text = re.sub(r"http\S+|www\S+", "", text)

    return text.strip()  # Strip remaining whitespace around text

print(preprocess_text("ML is <fun>"))