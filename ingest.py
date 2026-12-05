
import argparse
import hashlib
from pathlib import Path

import pymupdf

from app.knowledge import embed, get_collection


def chunks(text, size=1100, overlap=180):
    text = " ".join(text.split())
    step = size - overlap

    return [
        text[i:i + size]
        for i in range(0, len(text), step)
        if len(text[i:i + size]) > 80
    ]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        default=(
            "data/Medical_book.pdf"
            if Path("data/Medical_book.pdf").exists()
            else "data/medical_book.pdf"
        )
    )

    args = parser.parse_args()
    pdf = Path(args.pdf)

    if not pdf.exists():
        raise SystemExit(f"PDF not found: {pdf}")

    print(f"Opening PDF: {pdf}", flush=True)

    collection = get_collection()

    total_pages = 0
    total_chunks = 0
    empty_pages = []
    failed_pages = []

    with pymupdf.open(pdf) as doc:
        total_pages = len(doc)

        print(f"Total PDF pages: {total_pages}", flush=True)

        batch_ids = []
        batch_texts = []
        batch_metadata = []

        def upload_batch():
            nonlocal total_chunks

            if not batch_texts:
                return

            print(
                f"Generating embeddings for {len(batch_texts)} chunks...",
                flush=True
            )

            vectors = embed(batch_texts)

            collection.upsert(
                ids=batch_ids,
                documents=batch_texts,
                embeddings=vectors,
                metadatas=batch_metadata
            )

            total_chunks += len(batch_texts)

            print(
                f"Uploaded chunks: {total_chunks}",
                flush=True
            )

            batch_ids.clear()
            batch_texts.clear()
            batch_metadata.clear()

        for page_number, page in enumerate(doc, start=1):

            try:
                text = page.get_text()

                if not text.strip():
                    empty_pages.append(page_number)
                    continue

                for part, content in enumerate(
                    chunks(text),
                    start=1
                ):
                    key = hashlib.sha256(
                        f"{pdf.name}:{page_number}:{part}:{content}".encode()
                    ).hexdigest()

                    batch_ids.append(key)
                    batch_texts.append(content)

                    batch_metadata.append({
                        "page": page_number,
                        "file": pdf.name
                    })

            except Exception as error:
                failed_pages.append((page_number, str(error)))
                print(
                    f"PDF extraction failed on page {page_number}: {error}",
                    flush=True
                )
                continue

            if len(batch_texts) >= 50:
                upload_batch()

            if page_number % 50 == 0:
                print(
                    f"Processed pages: {page_number}/{total_pages} "
                    f"| Uploaded chunks: {total_chunks}",
                    flush=True
                )

        # Upload remaining chunks
        upload_batch()

    print("\nIngestion completed.")
    print(f"Total PDF pages: {total_pages}")
    print(f"Total chunks uploaded: {total_chunks}")
    print(f"Empty pages: {len(empty_pages)}")
    print(f"Failed PDF pages: {len(failed_pages)}")
    print(f"ChromaDB stored at: data/chroma_db")


if __name__ == "__main__":
    main()
