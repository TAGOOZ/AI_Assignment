import dspy


class RouteQuery(dspy.Signature):
    """Classify: rag (docs only), sql (database), hybrid (both)."""
    question: str = dspy.InputField()
    route: str = dspy.OutputField(desc="rag or sql or hybrid")


class ExtractConstraints(dspy.Signature):
    """Extract date range and entities from docs."""
    question: str = dspy.InputField()
    context: str = dspy.InputField()
    constraints: str = dspy.OutputField(desc="date_start|date_end|entities")


class GenerateSQL(dspy.Signature):
    """Generate a SQLite query for the Northwind retail database.
    
    CRITICAL RULES:
    1. Table "Order Details" MUST have double quotes (not OrderDetails)
    2. ALWAYS join Orders to "Order Details": Orders o JOIN "Order Details" od ON o.OrderID = od.OrderID
    3. Use date constraints from the constraints JSON (date_start, date_end)
    4. Filter categories through Products->Categories join
    5. Use DISTINCT table aliases: 'c' for Categories, 'cu' for Customers (never use same alias twice!)
    
    REQUIRED JOIN PATTERNS:
    - For order data: FROM Orders o JOIN "Order Details" od ON o.OrderID = od.OrderID
    - For products: JOIN Products p ON od.ProductID = p.ProductID
    - For categories: JOIN Categories c ON p.CategoryID = c.CategoryID
    - For customers: JOIN Customers cu ON o.CustomerID = cu.CustomerID
    
    QUERY PATTERNS:
    - "top customer": SELECT cu.CompanyName as customer ... GROUP BY cu.CompanyName ORDER BY ... DESC LIMIT 1
    - "top category": SELECT c.CategoryName as category ... GROUP BY c.CategoryName ORDER BY ... DESC LIMIT 1
    - "which category had highest": GROUP BY c.CategoryName ORDER BY ... DESC LIMIT 1 (NO category filter!)
    
    DATE FILTER: WHERE o.OrderDate >= 'YYYY-MM-DD' AND o.OrderDate <= 'YYYY-MM-DD'
    REVENUE: SUM(od.UnitPrice * od.Quantity * (1 - od.Discount))
    GROSS MARGIN: SUM((od.UnitPrice - 0.7*od.UnitPrice) * od.Quantity * (1 - od.Discount))
    """
    question: str = dspy.InputField(desc="Natural language question about retail data")
    db_schema: str = dspy.InputField(desc="Database schema with table and column info")
    constraints: str = dspy.InputField(desc="JSON with date_start, date_end, category - USE THESE VALUES IN YOUR SQL")
    sql: str = dspy.OutputField(desc="Valid SQLite query using Orders->\"Order Details\" join and constraint dates")


class RepairSQL(dspy.Signature):
    """Fix a SQL query that failed to execute. Keep the same goal as the original question.
    
    COMMON FIXES:
    - Table "Order Details" requires double quotes (not OrderDetails)
    - Use proper JOIN conditions: o.OrderID = od.OrderID
    - For CUSTOMER queries: JOIN Customers cu ON o.CustomerID = cu.CustomerID, SELECT cu.CompanyName
    - For CATEGORY queries: JOIN Categories c ON p.CategoryID = c.CategoryID, SELECT c.CategoryName
    - SQLite uses DATE() for date comparisons
    - Use DISTINCT aliases: 'c' for Categories, 'cu' for Customers
    """
    question: str = dspy.InputField(desc="The original question being answered")
    original_sql: str = dspy.InputField(desc="The SQL query that failed")
    error: str = dspy.InputField(desc="Error message from database")
    sql: str = dspy.OutputField(desc="Fixed SQLite query that answers the original question")


class SynthesizeAnswer(dspy.Signature):
    """Format answer per format_hint."""
    question: str = dspy.InputField()
    format_hint: str = dspy.InputField()
    data: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Answer in format_hint format")


class Router(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify = dspy.Predict(RouteQuery)
    
    def forward(self, question: str) -> str:
        result = self.classify(question=question)
        route = result.route.lower().strip()
        if route not in ["rag", "sql", "hybrid"]:
            route = "hybrid"
        return route


class SQLGenerator(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predictor = dspy.Predict(GenerateSQL)  # Named 'predictor' for DSPy optimization
        self.repair = dspy.Predict(RepairSQL)
    
    def forward(self, question: str, db_schema: str, constraints: str):
        result = self.predictor(question=question, db_schema=db_schema, constraints=constraints)
        return result  # Return full Prediction object for DSPy optimization
    
    def repair_sql(self, question: str, db_schema: str, original_sql: str, error: str) -> str:
        result = self.repair(question=question, original_sql=original_sql, error=error)
        return result.sql


class Synthesizer(dspy.Module):
    def __init__(self):
        super().__init__()
        self.synth = dspy.Predict(SynthesizeAnswer)
    
    def forward(self, question: str, format_hint: str, sql_result: str, doc_context: str) -> tuple[str, str]:
        data = f"SQL: {sql_result[:500]}\nDocs: {doc_context[:300]}"
        result = self.synth(question=question, format_hint=format_hint, data=data)
        return result.answer, ""


class Planner(dspy.Module):
    def __init__(self):
        super().__init__()
        self.extract = dspy.Predict(ExtractConstraints)
    
    def forward(self, question: str, context: str) -> dict:
        result = self.extract(question=question, context=context[:800])
        parts = result.constraints.split("|")
        return {
            "date_start": parts[0] if len(parts) > 0 else "",
            "date_end": parts[1] if len(parts) > 1 else "",
            "kpi_formula": "",
            "entities": parts[2] if len(parts) > 2 else ""
        }
