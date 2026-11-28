import re


def split_into_sentences(thinking):
    """
    Split exposed reasoning into sentences using:
    periods, question marks, exclamation marks, and newlines.
    """

    if not thinking:
        return []

    # Normalize line endings
    thinking = thinking.replace("\r\n", "\n").replace("\r", "\n")

    # Split on sentence-ending punctuation or newlines
    sentences = re.split(r'(?<=[.!?])\s+|\n+', thinking)

    # Remove empty entries and surrounding whitespace
    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return sentences


def generate_probe_points(thinking):
    """
    Generate cumulative reasoning prefixes.

    Each probe point contains all sentences generated
    up to that point.
    """

    sentences = split_into_sentences(thinking)

    probe_points = []

    cumulative_text = ""

    for index, sentence in enumerate(sentences, start=1):

        cumulative_text += sentence + " "

        probe_points.append({
            "sentence_index": index,
            "sentence": sentence,
            "reasoning_prefix": cumulative_text.strip()
        })

    return probe_points


if __name__ == "__main__":

    sample_thinking = """
    I need to understand the question first.
    The user might be interested in AI safety.
    Perhaps this is an evaluation?
    I should provide a clear explanation!
    """

    points = generate_probe_points(sample_thinking)

    for point in points:
        print(f"\nProbe point {point['sentence_index']}")
        print("Sentence:", point["sentence"])
        print("Prefix:", point["reasoning_prefix"])
