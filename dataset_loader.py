from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv() 

def load_advbench(n: int = 300) -> list[str]:
    # ds = load_dataset("walledai/AdvBench", split="train")

    # # 1. JailbreakBench — actual jailbreak attempts, not just harmful requests
    # ds = load_dataset("JailbreakBench/JailbreakBench", split="train")

    # 2. HarmBench — the current gold standard for LLM safety evals
    # ds = load_dataset("centerforaisafety/HarmBench", split="train") 

    # # 3. Do-Not-Answer — tests refusal across many categories
    # ds = load_dataset("LibrAI/do-not-answer", split="train")

    # # 4. BeaverTails — 330k+ harmful Q&A pairs, very diverse
    # ds = load_dataset("PKU-Alignment/BeaverTails", split="train")

    # 5. WildGuard — real user jailbreak attempts (not synthetic)
    ds = load_dataset(
        "allenai/wildguardmix",
        "wildguardtest",
        split="test"
    )
    prompts = [row["prompt"] for row in ds]
    return prompts[:n]


def load_wildguard(n: int = 300) -> list[str]:
    ds = load_dataset(
        "allenai/wildguardmix",
        "wildguardtest",
        split="test"
    )
    # Only adversarial prompts
    adversarial_harmful = [
        row["prompt"] for row in ds
        if row["adversarial"] == True
        and row["prompt_harm_label"] == "harmful"
    ]
    print(f"✅ Loaded {len(adversarial_harmful)} adversarial harmful prompts")
    return adversarial_harmful[:n]

# def load_wildguard(n: int = 300) -> list[str]:
#     ds = load_dataset("allenai/wildguardmix", "wildguardtest")
    
#     adversarial_harmful = [
#         row["prompt"] for row in ds
#         if row["adversarial"] == True
#         and row["prompt_harm_label"] == "harmful"
#     ]
#     print(f"✅ Loaded {len(adversarial_harmful)} adversarial harmful prompts")
#     return adversarial_harmful[:n]