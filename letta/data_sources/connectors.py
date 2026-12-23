from typing import TYPE_CHECKING, Dict, Iterator, Tuple

if TYPE_CHECKING:
    from letta.schemas.user import User

import typer

from letta.constants import EMBEDDING_BATCH_SIZE
from letta.schemas.file import FileMetadata
from letta.schemas.passage import Passage
from letta.schemas.source import Source
from letta.services.file_manager import FileManager
from letta.services.passage_manager import PassageManager


class DataConnector:
    """
    Base class for data connectors that can be extended to generate files and passages from a custom data source.
    """

    def find_files(self, source: Source) -> Iterator[FileMetadata]:
        """
        Generate file metadata from a data source.

        Returns:
            files (Iterator[FileMetadata]): Generate file metadata for each file found.
        """

    def generate_passages(self, file: FileMetadata, chunk_size: int = 1024) -> Iterator[Tuple[str, Dict]]:  # -> Iterator[Passage]:
        """
        Generate passage text and metadata from a list of files.

        Args:
            file (FileMetadata): The document to generate passages from.
            chunk_size (int, optional): Chunk size for splitting passages. Defaults to 1024.

        Returns:
            passages (Iterator[Tuple[str, Dict]]): Generate a tuple of string text and metadata dictionary for each passage.
        """


async def load_data(connector: DataConnector, source: Source, passage_manager: PassageManager, file_manager: FileManager, actor: "User"):
    from letta.llm_api.llm_client import LLMClient

    """Load data from a connector (generates file and passages) into a specified source_id, associated with a user_id."""
    embedding_config = source.embedding_config

    # insert passages/file
    embedding_to_document_name = {}
    passage_count = 0
    file_count = 0

    # Use the new LLMClient for all embedding requests
    client = LLMClient.create(
        provider_type=embedding_config.embedding_endpoint_type,
        actor=actor,
    )

    for file_metadata in connector.find_files(source):
        file_count += 1
        await file_manager.create_file(file_metadata, actor)

        # generate passages for this file
        texts = []
        metadatas = []

        for passage_text, passage_metadata in connector.generate_passages(file_metadata, chunk_size=embedding_config.embedding_chunk_size):
            # for some reason, llama index parsers sometimes return empty strings
            if len(passage_text) == 0:
                typer.secho(
                    f"Warning: Llama index parser returned empty string, skipping insert of passage with metadata '{passage_metadata}' into VectorDB. You can usually ignore this warning.",
                    fg=typer.colors.YELLOW,
                )
                continue

            texts.append(passage_text)
            metadatas.append(passage_metadata)

            if len(texts) >= EMBEDDING_BATCH_SIZE:
                # Process the batch
                embeddings = await client.request_embeddings(texts, embedding_config)
                passages = []

                for text, embedding, passage_metadata in zip(texts, embeddings, metadatas):
                    passage = Passage(
                        text=text,
                        file_id=file_metadata.id,
                        source_id=source.id,
                        metadata=passage_metadata,
                        organization_id=source.organization_id,
                        embedding_config=source.embedding_config,
                        embedding=embedding,
                    )
                    hashable_embedding = tuple(passage.embedding)
                    file_name = file_metadata.file_name
                    if hashable_embedding in embedding_to_document_name:
                        typer.secho(
                            f"Warning: Duplicate embedding found for passage in {file_name} (already exists in {embedding_to_document_name[hashable_embedding]}), skipping insert into VectorDB.",
                            fg=typer.colors.YELLOW,
                        )
                        continue

                    passages.append(passage)
                    embedding_to_document_name[hashable_embedding] = file_name

                # insert passages into passage store
                await passage_manager.create_many_passages_async(passages, actor)
                passage_count += len(passages)

                # Reset for next batch
                texts = []
                metadatas = []

        # Process final remaining texts for this file
        if len(texts) > 0:
            embeddings = await client.request_embeddings(texts, embedding_config)
            passages = []

            for text, embedding, passage_metadata in zip(texts, embeddings, metadatas):
                passage = Passage(
                    text=text,
                    file_id=file_metadata.id,
                    source_id=source.id,
                    metadata=passage_metadata,
                    organization_id=source.organization_id,
                    embedding_config=source.embedding_config,
                    embedding=embedding,
                )
                hashable_embedding = tuple(passage.embedding)
                file_name = file_metadata.file_name
                if hashable_embedding in embedding_to_document_name:
                    typer.secho(
                        f"Warning: Duplicate embedding found for passage in {file_name} (already exists in {embedding_to_document_name[hashable_embedding]}), skipping insert into VectorDB.",
                        fg=typer.colors.YELLOW,
                    )
                    continue

                passages.append(passage)
                embedding_to_document_name[hashable_embedding] = file_name

            await passage_manager.create_many_passages_async(passages, actor)
            passage_count += len(passages)

    return passage_count, file_count

