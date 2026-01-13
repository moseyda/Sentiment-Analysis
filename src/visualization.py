import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter


def plot_wordcloud(text_series, output_path: str):
    combined_text = " ".join(text_series)
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color="white"
    ).generate(combined_text)

    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_top_words(text_series, top_n: int, output_path: str):
    tokens = " ".join(text_series).split()
    freq_dist = Counter(tokens).most_common(top_n)

    words, counts = zip(*freq_dist)

    plt.figure(figsize=(8, 6))
    plt.barh(words, counts)
    plt.gca().invert_yaxis()
    plt.xlabel("Frequency")
    plt.title(f"Top {top_n} Most Frequent Words")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
