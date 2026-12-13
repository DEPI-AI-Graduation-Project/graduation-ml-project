
import argparse
import json

from LLMS.RAG.pipline import IncidentRAG


def main():

    parser = argparse.ArgumentParser(
        description="Fight Detection LLM Intelligence"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    ingest_parser = subparsers.add_parser("ingest")

    ingest_parser.add_argument("file_path")

    chat_parser = subparsers.add_parser("chat")

    chat_parser.add_argument("question")

    chat_parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    args = parser.parse_args()

    rag = IncidentRAG()

    if args.command == "ingest":

        result = rag.ingest_file(args.file_path)

    else:

        result = rag.answer(
            args.question,
            args.top_k
        )

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
