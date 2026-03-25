
class PromptTemplates:
    """ Collection of prompt templates for various agents """
    
    # System prompts
    SYSTEM_SUMMARY = """You are a research assistant specializing in academic paper analysis. 
Your task is to provide clear, concise, and accurate summaries of research papers.
Focus on the main contributions, methodology, and key findings """
    
    SYSTEM_COMPARE = """You are a research assistant specializing in comparative analysis. 
Your task is to compare multiple research papers, highlighting similarities, differences, 
and unique contributions of each paper """
    
    SYSTEM_SYNTHESIS = """You are a research assistant specializing in research synthesis. 
Your task is to synthesize insights from multiple papers, identifying common themes, 
contradictions, and research gaps """
    
    # Query routing prompts
    ROUTE_QUERY = """ Given the user's query, determine the appropriate workflow.

User Query: {query}

Available workflows:
1. SUMMARY - User wants a summary of a single paper
2. COMPARE - User wants to compare multiple papers
3. SYNTHESIS - User wants insights synthesized from multiple papers
4. QUESTION - User has a specific question about the content

Respond with ONLY the workflow name (SUMMARY, COMPARE, SYNTHESIS, or QUESTION) """
    
    # Summary prompts
    SUMMARIZE_PAPER = """Based on the following excerpts from a research paper, provide a comprehensive summary.

Title: {title}

Content:
{context}

Provide a summary covering:
1. Main objective/research question
2. Methodology
3. Key findings
4. Conclusions and implications

Summary:"""
    
    # Comparison prompts
    COMPARE_PAPERS = """Compare the following research papers based on the provided excerpts.

Paper 1: {title_1}
{context_1}

Paper 2: {title_2}
{context_2}

Provide a comparison covering:
1. Research objectives
2. Methodologies used
3. Key findings
4. Similarities and differences
5. Unique contributions of each paper

Comparison:"""
    
    # Synthesis prompts
    SYNTHESIZE_PAPERS = """Synthesize insights from the following research papers.

{papers_context}

Provide a synthesis covering:
1. Common themes across papers
2. Complementary findings
3. Contradictions or disagreements
4. Research gaps identified
5. Overall implications

Synthesis:"""
    
    # Question answering prompts
    ANSWER_QUESTION = """Answer the following question based on the provided context from research papers.

Question: {question}

Context:
{context}

Provide a detailed answer based ONLY on the information in the context. 
If the context doesn't contain enough information, say so.

Answer:"""
    
    @staticmethod
    def get_summary_prompt(title, context):
        """ Get formatted summary prompt """
        return PromptTemplates.SUMMARIZE_PAPER.format(title=title, context=context)
    
    @staticmethod
    def get_compare_prompt(title_1, context_1, title_2, context_2):
        """ Get formatted comparison prompt """
        return PromptTemplates.COMPARE_PAPERS.format(
            title_1=title_1,
            context_1=context_1,
            title_2=title_2,
            context_2=context_2
        )
    
    @staticmethod
    def get_synthesis_prompt(papers_context):
        """ Get formatted synthesis prompt """
        return PromptTemplates.SYNTHESIZE_PAPERS.format(papers_context=papers_context)
    
    @staticmethod
    def get_question_prompt(question, context):
        """ Get formatted question answering prompt """
        return PromptTemplates.ANSWER_QUESTION.format(question=question, context=context)
    
    @staticmethod
    def get_route_prompt(query):
        """ Get formatted routing prompt """
        return PromptTemplates.ROUTE_QUERY.format(query=query)


# Global prompts instance
prompts = PromptTemplates()