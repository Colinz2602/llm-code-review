import chromadb

client = chromadb.PersistentClient(path="data/chroma")

for collection in client.list_collections():
    print("Collection:", collection.name)

    data = collection.get(include=["metadatas", "documents"])

    print("Total chunks:", len(data["ids"]))

    for i, metadata in enumerate(data["metadatas"]):
        print(f"\n--- Chunk {i + 1} ---")
        print("ID:", data["ids"][i])
        print("Metadata:", metadata)
        print("Code:", data["documents"][i][:500])
