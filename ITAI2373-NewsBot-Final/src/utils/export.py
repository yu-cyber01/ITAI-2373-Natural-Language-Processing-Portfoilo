
from pathlib import Path

class ResultExporter:
    """Export NewsBot analysis and conversational results."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_articles(self, articles, filename="search_results.csv"):
        path = self.output_dir / filename
        articles.to_csv(path, index=False)
        return path

    def export_response(self, response, filename="newsbot_report.txt"):
        path = self.output_dir / filename
        path.write_text(response, encoding="utf-8")
        return path
