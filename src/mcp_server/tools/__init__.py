"""
MCP Server Tools.

This package contains the MCP tool definitions exposed to clients.
"""

from src.mcp_server.tools.query_knowledge_hub import (
    TOOL_NAME as QUERY_KNOWLEDGE_HUB_NAME,
    TOOL_DESCRIPTION as QUERY_KNOWLEDGE_HUB_DESCRIPTION,
    TOOL_INPUT_SCHEMA as QUERY_KNOWLEDGE_HUB_SCHEMA,
    QueryKnowledgeHubTool,
    query_knowledge_hub_handler,
    register_tool as register_query_knowledge_hub,
)
from src.mcp_server.tools.search_products import (
    TOOL_NAME as SEARCH_PRODUCTS_NAME,
    TOOL_DESCRIPTION as SEARCH_PRODUCTS_DESCRIPTION,
    TOOL_INPUT_SCHEMA as SEARCH_PRODUCTS_SCHEMA,
    SearchProductsTool,
    search_products_handler,
    register_tool as register_search_products,
)
from src.mcp_server.tools.compare_products import (
    TOOL_NAME as COMPARE_PRODUCTS_NAME,
    TOOL_DESCRIPTION as COMPARE_PRODUCTS_DESCRIPTION,
    TOOL_INPUT_SCHEMA as COMPARE_PRODUCTS_SCHEMA,
    CompareProductsTool,
    compare_products_handler,
    register_tool as register_compare_products,
)
from src.mcp_server.tools.get_recommendations import (
    TOOL_NAME as GET_RECOMMENDATIONS_NAME,
    TOOL_DESCRIPTION as GET_RECOMMENDATIONS_DESCRIPTION,
    TOOL_INPUT_SCHEMA as GET_RECOMMENDATIONS_SCHEMA,
    GetRecommendationsTool,
    get_recommendations_handler,
    register_tool as register_get_recommendations,
)
from src.mcp_server.tools.get_product_detail import (
    TOOL_NAME as GET_PRODUCT_DETAIL_NAME,
    TOOL_DESCRIPTION as GET_PRODUCT_DETAIL_DESCRIPTION,
    TOOL_INPUT_SCHEMA as GET_PRODUCT_DETAIL_SCHEMA,
    GetProductDetailTool,
    get_product_detail_handler,
    register_tool as register_get_product_detail,
)
from src.mcp_server.tools.ask_shopping_guide import (
    TOOL_NAME as ASK_SHOPPING_GUIDE_NAME,
    TOOL_DESCRIPTION as ASK_SHOPPING_GUIDE_DESCRIPTION,
    TOOL_INPUT_SCHEMA as ASK_SHOPPING_GUIDE_SCHEMA,
    AskShoppingGuideTool,
    ask_shopping_guide_handler,
    register_tool as register_ask_shopping_guide,
)

__all__ = [
    "QUERY_KNOWLEDGE_HUB_NAME",
    "QUERY_KNOWLEDGE_HUB_DESCRIPTION",
    "QUERY_KNOWLEDGE_HUB_SCHEMA",
    "QueryKnowledgeHubTool",
    "query_knowledge_hub_handler",
    "register_query_knowledge_hub",
    "SEARCH_PRODUCTS_NAME",
    "SEARCH_PRODUCTS_DESCRIPTION",
    "SEARCH_PRODUCTS_SCHEMA",
    "SearchProductsTool",
    "search_products_handler",
    "register_search_products",
    "COMPARE_PRODUCTS_NAME",
    "COMPARE_PRODUCTS_DESCRIPTION",
    "COMPARE_PRODUCTS_SCHEMA",
    "CompareProductsTool",
    "compare_products_handler",
    "register_compare_products",
    "GET_RECOMMENDATIONS_NAME",
    "GET_RECOMMENDATIONS_DESCRIPTION",
    "GET_RECOMMENDATIONS_SCHEMA",
    "GetRecommendationsTool",
    "get_recommendations_handler",
    "register_get_recommendations",
    "GET_PRODUCT_DETAIL_NAME",
    "GET_PRODUCT_DETAIL_DESCRIPTION",
    "GET_PRODUCT_DETAIL_SCHEMA",
    "GetProductDetailTool",
    "get_product_detail_handler",
    "register_get_product_detail",
    "ASK_SHOPPING_GUIDE_NAME",
    "ASK_SHOPPING_GUIDE_DESCRIPTION",
    "ASK_SHOPPING_GUIDE_SCHEMA",
    "AskShoppingGuideTool",
    "ask_shopping_guide_handler",
    "register_ask_shopping_guide",
]
