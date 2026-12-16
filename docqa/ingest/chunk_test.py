import absl.testing.absltest

from docqa.ingest import chunk, extract


def _word_count(text: str) -> int:
    return len(text.split())


class ChunkPagesTest(absl.testing.absltest.TestCase):
    def test_keeps_source_page_and_index(self) -> None:
        pages = [
            extract.Page(source="a.pdf", page=1, text="One short page."),
            extract.Page(source="b.pdf", page=3, text="Another short page."),
        ]

        chunks = chunk.chunk_pages(pages, chunk_size_tokens=10, overlap_tokens=2, token_count=_word_count)

        self.assertEqual([(c.source, c.page, c.index) for c in chunks], [("a.pdf", 1, 0), ("b.pdf", 3, 0)])

    def test_packs_sentences_up_to_the_token_cap(self) -> None:
        page = extract.Page(source="doc.pdf", page=4, text="One two three. Four five six. Seven eight nine.")

        chunks = chunk.chunk_pages([page], chunk_size_tokens=6, overlap_tokens=0, token_count=_word_count)

        self.assertEqual([c.text for c in chunks], ["One two three. Four five six.", "Seven eight nine."])
        self.assertEqual([c.index for c in chunks], [0, 1])
        self.assertTrue(all(_word_count(c.text) <= 6 for c in chunks))

    def test_next_chunk_starts_with_tail_of_previous_chunk(self) -> None:
        page = extract.Page(source="doc.pdf", page=2, text="One two three. Four five six. Seven eight nine.")

        chunks = chunk.chunk_pages([page], chunk_size_tokens=6, overlap_tokens=2, token_count=_word_count)

        self.assertEqual(chunks[0].text, "One two three. Four five six.")
        self.assertTrue(chunks[0].text.endswith("five six."))
        self.assertTrue(chunks[1].text.startswith("five six."))
        self.assertIn("Seven eight nine.", chunks[1].text)
        self.assertTrue(all(_word_count(c.text) <= 6 for c in chunks))

    def test_empty_pages_produce_no_chunks(self) -> None:
        pages = [
            extract.Page(source="doc.pdf", page=1, text=""),
            extract.Page(source="doc.pdf", page=2, text="   \n  "),
            extract.Page(source="doc.pdf", page=3, text="Actual text."),
        ]

        chunks = chunk.chunk_pages(pages, chunk_size_tokens=10, overlap_tokens=2, token_count=_word_count)

        self.assertEqual([(c.page, c.text) for c in chunks], [(3, "Actual text.")])

    def test_long_sentence_is_split_without_losing_words(self) -> None:
        text = " ".join(f"w{i}" for i in range(12)) + "."
        page = extract.Page(source="doc.pdf", page=1, text=text)

        chunks = chunk.chunk_pages([page], chunk_size_tokens=5, overlap_tokens=0, token_count=_word_count)

        self.assertLen(chunks, 3)
        self.assertTrue(all(_word_count(c.text) <= 5 for c in chunks))
        self.assertEqual(" ".join(c.text for c in chunks), text)

    def test_overlap_still_fits_for_a_long_sentence(self) -> None:
        text = " ".join(f"w{i}" for i in range(12)) + "."
        page = extract.Page(source="doc.pdf", page=1, text=text)

        chunks = chunk.chunk_pages([page], chunk_size_tokens=7, overlap_tokens=2, token_count=_word_count)

        self.assertLen(chunks, 2)
        self.assertTrue(chunks[0].text.endswith("w5 w6"))
        self.assertTrue(chunks[1].text.startswith("w5 w6"))
        self.assertTrue(all(_word_count(c.text) <= 7 for c in chunks))

    def test_invalid_parameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            chunk.chunk_pages([], chunk_size_tokens=0)
        with self.assertRaises(ValueError):
            chunk.chunk_pages([], chunk_size_tokens=10, overlap_tokens=-1)
        with self.assertRaises(ValueError):
            chunk.chunk_pages([], chunk_size_tokens=10, overlap_tokens=10)


if __name__ == "__main__":
    absl.testing.absltest.main()
