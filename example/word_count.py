def count_words(text):
    counts = {}
    current = ""
    for ch in text:
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            current = current + ch.lower()
        elif current != "":
            counts[current] = counts.get(current, 0) + 1
            current = ""
        else:
            current = ""
    if current != "":
        counts[current] = counts.get(current, 0) + 1
    return counts
