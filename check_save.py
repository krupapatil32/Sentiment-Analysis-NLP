import os

folder = r"C:\Users\Krupa Patil\NLP project\trained_sentiment_model"

print("=" * 50)
print("MODEL CHECK")
print("=" * 50)

if not os.path.exists(folder):
    print("❌ Folder not found")
else:
    files = os.listdir(folder)

    print("\nFiles:")
    for f in files:
        print("-", f)

    print("\nChecks:")
    print("Model (.bin):", os.path.exists(os.path.join(folder, "pytorch_model.bin")))
    print("Model (.safetensors):", os.path.exists(os.path.join(folder, "model.safetensors")))
    print("Tokenizer:", os.path.exists(os.path.join(folder, "tokenizer.json")))
    print("Labels.npy:", os.path.exists(os.path.join(folder, "labels.npy")))
    print("Label_classes.npy:", os.path.exists(os.path.join(folder, "label_classes.npy")))

    if not (os.path.exists(os.path.join(folder, "labels.npy")) or 
            os.path.exists(os.path.join(folder, "label_classes.npy"))):
        print("\n⚠️ Labels missing → create manually!")

print("\nWorking Dir:", os.getcwd())
print("=" * 50)