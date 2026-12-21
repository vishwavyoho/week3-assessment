from transformers import AutoTokenizer, pipeline

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

sentences = [
    "I cannot log into my account.",
    "My credit card payment failed."
]

print("DISTILBERT TOKENIZER")

for sentence in sentences:

    encoded = tokenizer(sentence)

    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.convert_ids_to_tokens(
        encoded["input_ids"]
    ))
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])


print("\nSENTIMENT ANALYSIS")

sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=-1
)

sentences = [
    "I am happy with the customer service.",
    "The application keeps crashing.",
    "The support team resolved my issue quickly."
]

for sentence in sentences:

    result = sentiment(sentence)[0]

    print("\nText:", sentence)
    print("Sentiment:", result["label"])
    print("Confidence:", round(result["score"], 4))


print("\nNAMED ENTITY RECOGNITION")

ner = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple",
    device=-1
)

sentences = [
    "Vishwa works at YOHO Technologies in Chennai.",
    "Google was founded by Larry Page and Sergey Brin.",
    "Microsoft is headquartered in Washington."
]

for sentence in sentences:

    print("\nSentence:", sentence)

    for entity in ner(sentence):

        print(
            "Entity:", entity["word"],
            "| Type:", entity["entity_group"],
            "| Confidence:", round(float(entity["score"]), 4)
        )

print("\nTransformer basics completed successfully.")
