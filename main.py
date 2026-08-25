from llm_sdk.llm_sdk import Small_LLM_Model


model = Small_LLM_Model()

text = "What is the sum of 2 and 3?"

tokens = model.encode(text)
input_ids = tokens[0].tolist()

print("Initial text:", text)
print("Initial tokens:", input_ids)

for step in range(10):
    logits = model.get_logits_from_input_ids(input_ids)

    best_token_id = max(
        range(len(logits)),
        key=lambda i: logits[i]
    )

    best_token = model.decode([best_token_id])

    print(
        f"Step {step + 1}: "
        f"ID={best_token_id}, "
        f"token={best_token!r}, "
        f"logit={logits[best_token_id]:.4f}"
    )

    input_ids.append(best_token_id)

print("\nFinal generation:")
print(model.decode(input_ids))