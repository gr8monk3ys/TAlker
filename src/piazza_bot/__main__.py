"""Piazza from the command line.

python -m src.piazza_bot draft    draft replies to open questions into the queue
python -m src.piazza_bot post     post approved replies (dry run by default)
python -m src.piazza_bot export   save open questions to data/posts.csv
"""

import argparse

from .bot import posting_enabled, rag_handler
from .drafts import DraftQueue
from .profile import Profile


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.piazza_bot",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=["draft", "post", "export"])
    command = parser.parse_args(argv).command

    bot = Profile().bot(DraftQueue())
    if command == "draft":
        from src.dashboard.llm import LlmChain

        bot.register_post_handler(rag_handler(LlmChain()))
        print(f"{bot.draft_replies()} new draft(s). Nothing was posted.")
    elif command == "post":
        for result in bot.post_approved():
            print(f"@{result.draft.post_id}: {result.outcome}")
        if not posting_enabled():
            print("Dry run. Set PIAZZA_POST_ENABLED=true to post.")
    else:
        bot.export_posts()
        print(f"{len(bot.df)} open question(s) saved.")


if __name__ == "__main__":
    main()
