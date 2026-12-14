import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from judge import FakeJudge
from navigate import navigate, retrieval_config
from structured_corpus import (build_corpus_tree, chunk_paragraphs, load_documents,
                               parse_html, parse_markdown, parse_plain_text, passage_text,
                               path_segments, structure_report)
from tree import walk

HERE = Path(__file__).resolve().parent
SITE = HERE / "examples" / "nolan_site"


def titles(section):
    return [(c.title, titles(c)) if c.children else c.title for c in section.children]


def by_id(root):
    return {n.id: n for n in walk(root)}


class ParserTest(unittest.TestCase):
    def test_markdown_headings_nest_and_single_h1_is_title(self):
        s = parse_markdown("# Doc\n\nIntro.\n\n## A\n\nText a.\n\n### A1\n\nText a1.\n\n## B\n\nText b.\n")
        self.assertEqual(s.title, "Doc")
        self.assertEqual(s.paragraphs, ["Intro."])
        self.assertEqual(titles(s), [("A", ["A1"]), "B"])
        self.assertEqual(s.children[0].children[0].paragraphs, ["Text a1."])

    def test_markdown_setext_and_fenced_code(self):
        s = parse_markdown("Title\n=====\n\nx\n\nPart\n----\n\n```\n# not a heading\n```\n")
        self.assertEqual(s.title, "Title")  # a single setext H1 is the document title
        self.assertEqual(titles(s), ["Part"])
        self.assertIn("# not a heading", " ".join(s.children[0].paragraphs))

    def test_markdown_list_items_are_separate_lines(self):
        s = parse_markdown("- one\n- two\n")
        self.assertEqual(s.paragraphs, ["- one", "- two"])

    def test_html_skips_boilerplate_and_uses_title(self):
        s = parse_html("<title>Page</title><nav>menu</nav><h1>Page</h1><p>Lead.</p>"
                       "<h2>Sec</h2><p>Body &amp; more.</p><ul><li>a</li><li>b</li></ul>"
                       "<script>x()</script><footer>f</footer>")
        self.assertEqual(s.title, "Page")
        self.assertEqual(s.paragraphs, ["Lead."])
        self.assertEqual(titles(s), ["Sec"])
        self.assertEqual(s.children[0].paragraphs, ["Body & more.", "a", "b"])
        self.assertNotIn("menu", json.dumps(s.__dict__, default=lambda o: o.__dict__))

    def test_plain_text_layout_headings(self):
        s = parse_plain_text("GUIDE\n\nIntro text here.\n\n1. Eligibility\n\nYou qualify if.\n\n"
                             "1.1 Income\n\nBelow the limit.\n\nNotes:\n\nKeep receipts.\n")
        self.assertEqual(s.title, "GUIDE")
        self.assertEqual(s.paragraphs, ["Intro text here."])
        self.assertEqual(titles(s), [("1. Eligibility", ["1.1 Income", "Notes"])])
        self.assertEqual(s.source, "layout")

    def test_plain_text_sentences_are_not_headings(self):
        s = parse_plain_text("This is a sentence.\n\nAnother one, with commas,\n\nlast line")
        self.assertEqual(s.children, [])
        self.assertEqual(s.source, "none")


class ChunkTest(unittest.TestCase):
    def test_short_paragraphs_merge_and_long_ones_split_at_sentences(self):
        self.assertEqual(chunk_paragraphs(["a.", "b."], 100, 20), ["a. b."])
        long = " ".join(f"Sentence {i} is here." for i in range(20))
        parts = chunk_paragraphs([long], 100, 10)
        self.assertTrue(all(len(p) <= 100 for p in parts))
        self.assertEqual(" ".join(parts), long)

    def test_oversized_sentence_is_hard_split(self):
        parts = chunk_paragraphs(["x" * 250], 100, 10)
        self.assertEqual([len(p) for p in parts], [100, 100, 50])


class TreeTest(unittest.TestCase):
    def test_path_segments(self):
        self.assertEqual(path_segments("https://ex.org/help/tax-refunds/apply.html"),
                         ["ex.org", "help", "tax refunds"])
        self.assertEqual(path_segments("benefits/disability/page"), ["benefits", "disability"])
        self.assertEqual(path_segments(None), [])

    def test_folders_from_paths_drop_shared_prefix_and_merge_chains(self):
        docs = [{"format": "markdown", "text": "# A\n\nalpha", "path": "https://h/x/y/a"},
                {"format": "markdown", "text": "# B\n\nbeta", "path": "https://h/x/y/b"},
                {"format": "markdown", "text": "# C\n\ngamma", "path": "https://h/x/z/q/c"}]
        root = build_corpus_tree(docs)
        folders = [c.payload["folder"] for c in root.children]
        self.assertEqual(folders, ["y", "z/q"])  # h/x shared by all; z -> q merged
        self.assertIn("covers: A, B", root.children[0].description)

    def test_wrapper_heading_folds_and_single_passage_section_is_a_leaf(self):
        md = "# Doc\n\n## Production\n\n### Casting\n\nCast text.\n\n## Plot\n\nPlot text.\n"
        root = build_corpus_tree([{"format": "markdown", "text": md}])
        doc = root.children[0]
        kids = [(c.id, c.is_leaf, c.payload["kind"]) for c in doc.children]
        self.assertEqual(kids, [("d0/s0", True, "passage"), ("d0/s1", True, "passage")])
        self.assertIn("Doc > Production > Casting: Cast text.", doc.children[0].description)

    def test_descriptions_name_children_and_passages_carry_their_path(self):
        root = build_corpus_tree(load_documents([SITE]))
        nodes = by_id(root)
        memento = next(n for n in nodes.values() if n.description.startswith("Memento (film):"))
        self.assertIn("covers: Plot, Production", memento.description)
        texts = passage_text(root)
        where = {t: w for w, t in texts.values()}
        leonard = next(t for t in where if "Leonard Shelby, a man" in t)
        self.assertEqual(where[leonard], "Memento (film) > Plot")

    def test_ids_unique_and_documents_without_text_dropped(self):
        docs = load_documents([SITE]) + [{"format": "text", "text": "   "}]
        root = build_corpus_tree(docs)
        ids = [n.id for n in walk(root)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sum(n.payload.get("kind") == "document" for n in walk(root)), 3)

    def test_unknown_format_rejected(self):
        with self.assertRaises(ValueError):
            build_corpus_tree([{"format": "pdf", "text": "x"}])

    def test_report_counts_sources_and_flags_layout_and_flat_documents(self):
        report = structure_report(build_corpus_tree(load_documents([SITE])))
        self.assertEqual(report["kinds"]["document"], 3)
        self.assertEqual(set(report["structure_sources"]), {"path", "html", "markdown", "layout"})
        self.assertIn("layout_headings", [w["code"] for w in report["warnings"]])
        flat = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(30))
        report = structure_report(build_corpus_tree([{"format": "text", "text": flat, "title": "T"}],
                                                    max_chars=250))
        self.assertIn("flat_long_document", [w["code"] for w in report["warnings"]])


class LoaderTest(unittest.TestCase):
    def test_directory_files_and_demo_json(self):
        docs = load_documents([SITE])
        self.assertEqual(sorted(d["path"] for d in docs),
                         ["films/gladiator.html", "films/memento.md", "people/christopher_nolan.txt"])
        demo = load_documents([HERE / "examples" / "nolan_corpus.json"])
        self.assertEqual(demo[0]["title"], "Christopher Nolan")
        self.assertEqual(demo[0]["format"], "markdown")

    def test_unsupported_file_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.pdf"
            path.write_bytes(b"%PDF")
            with self.assertRaises(ValueError):
                load_documents([path])


class NavigationTest(unittest.TestCase):
    def test_pruned_document_sections_are_never_judged(self):
        root = build_corpus_tree(load_documents([SITE]))
        nodes = by_id(root)
        gladiator = next(n for n in nodes.values() if n.payload.get("kind") == "document"
                         and n.description.startswith("Gladiator"))
        memento = next(n for n in nodes.values() if n.payload.get("kind") == "document"
                       and n.description.startswith("Memento"))
        scores = {n.id: .9 for n in root.children}
        scores.update({memento.id: .95, gladiator.id: .05})
        judge = FakeJudge(scores)
        navigate(root, "q", judge, retrieval_config(k=1, m=0))
        judged = {i for _, ids in judge.calls for i in ids}
        self.assertFalse(judged & {c.id for c in gladiator.children})

    def test_cli_ask_fake(self):
        import main
        out = io.StringIO()
        with redirect_stdout(out):
            code = main.main(["ask", "Who is Leonard?", "--fake", "--docs", str(SITE),
                              "--top-r", "2"], env_paths=[])
        self.assertEqual(code, 0)
        self.assertIn("final passage ranking:", out.getvalue())
        self.assertIn("structure from", out.getvalue())


if __name__ == "__main__":
    unittest.main()
