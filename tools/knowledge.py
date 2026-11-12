# tools/knowledge.py

from tools.base import BaseTool
from tools.schemas import SearchKnowledgeBaseArgs, SearchKnowledgeBaseResult, \
ListDocumentsArgs,ListDocumentsResult,GetDocumentMetadataArgs, GetDocumentMetadataResult

from services.search_service import SearchService


########################
# Search
########################


class SearchKnowledgeBaseTool(BaseTool):

    name = "search_knowledge_base"

    description = (
        "Search the enterprise knowledge base for information needed "
        "to answer a user's question. Use this tool when the user asks "
        "about document contents, policies, procedures, rules, or facts "
        "stored inside the knowledge base."
    )

    args_schema = SearchKnowledgeBaseArgs
    result_schema = SearchKnowledgeBaseResult

    def __init__(self, search_service: SearchService):
        self.search_service = search_service

    async def execute(self, args: SearchKnowledgeBaseArgs) -> SearchKnowledgeBaseResult:

        results = await self.search_service.search(
            query=args.query,
            top_k=args.top_k,
        )

        return SearchKnowledgeBaseResult(results=results)


########################
# List Document
########################


class ListDocumentsTool(BaseTool):

    name = "list_documents"

    description = (
        "List the documents currently available in the enterprise "
        "knowledge base. Use this tool when the user asks what documents "
        "or files are available. Do not use it to search document contents."
    )

    args_schema = ListDocumentsArgs
    result_schema = ListDocumentsResult

    def __init__(self, document_repository):
        self.document_repository = document_repository

    async def execute(self, args: ListDocumentsArgs,) -> ListDocumentsResult:

        documents = await self.document_repository.list_documents()

        return ListDocumentsResult(
            documents=documents
        )
        

########################
# Document Meta
########################


class GetDocumentMetadataTool(BaseTool):

    name = "get_document_metadata"

    description = (
        "Get metadata for one specific document when its document_id "
        "is known. Use this for document-level information such as "
        "filename, checksum, or other stored metadata. Do not use it "
        "to search the contents of the document."
    )

    args_schema = GetDocumentMetadataArgs
    result_schema = GetDocumentMetadataResult

    def __init__(self, document_repository):
        self.document_repository = document_repository

    async def execute(
        self,
        args: GetDocumentMetadataArgs,
    ) -> GetDocumentMetadataResult:

        document = await self.document_repository.get_document_metadata(
            args.document_id
        )

        if document is None:
            raise ValueError(
                f"Document not found: {args.document_id}"
            )

        return GetDocumentMetadataResult(
            document=document
        )