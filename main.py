"""
RAG Chatbot - Main Entry Point
Run this file in PyCharm to start the chatbot.
"""

from chatbot import RAGChatbot


def main():
    print("=" * 60)
    print("  RAG Chatbot - PDF Knowledge Base Q&A")
    print("=" * 60)
    print()

    # Initialize the chatbot
    bot = RAGChatbot()

    # Check if we already have an indexed knowledge base
    if bot.vector_store.is_empty():
        print("No knowledge base found. Starting ingestion...")
        print()
        pdf_folder = input("Enter path to your PDF folder (or press Enter for './pdfs'): ").strip()
        if not pdf_folder:
            pdf_folder = "./pdfs"

        bot.ingest_pdfs(pdf_folder)
    else:
        print(f"Loaded existing knowledge base with {bot.vector_store.count()} chunks.")
        reindex = input("Re-ingest PDFs? (y/n, default n): ").strip().lower()
        if reindex == "y":
            pdf_folder = input("Enter path to your PDF folder: ").strip()
            bot.ingest_pdfs(pdf_folder)

    print()
    print("Knowledge base ready. Start asking questions!")
    print("Commands: 'quit' to exit, 'stats' to see DB info, 'reset' to clear DB")
    print("-" * 60)

    # Main chat loop
    while True:
        print()
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if user_input.lower() == "stats":
            bot.print_stats()
            continue

        if user_input.lower() == "reset":
            confirm = input("Are you sure you want to clear the vector DB? (yes/no): ")
            if confirm.lower() == "yes":
                bot.vector_store.reset()
                print("Vector DB cleared.")
            continue

        # Answer the question
        answer = bot.answer(user_input)
        print()
        print("Assistant:", answer["response"])
        print()
        print("Sources:")
        for src in answer["sources"]:
            print(f"  - {src['file']}  |  Page {src['page']}  |  Score: {src['score']:.3f}")


if __name__ == "__main__":
    main()
