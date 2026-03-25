import gradio as gr
from pathlib import Path
import tempfile
from datetime import datetime
from src.orchestrator.workflow import WorkflowOrchestrator
from src.utils.logger import log
from config.settings import settings


class ResearchMateApp:
    """ResearchMate Gradio application."""
    
    def __init__(self):
        """Initialize the application."""
        self.orchestrator = WorkflowOrchestrator()
        self.temp_dir = Path(tempfile.mkdtemp())
        self.current_doc_ids = []
        log.info(f"ResearchMate app initialized. Temp dir: {self.temp_dir}")
    
    def process_uploaded_files(self, files, progress=gr.Progress()):
        """ Process uploaded PDF files using progress tracker and return
            tuple of status and details """
        try:
            if not files:
                return "No files uploaded", ""
            log.info(f"Processing {len(files)} uploaded files")
            
            # Validate files
            file_paths = []
            for file in files:
                file_path = Path(file.name)
                if file_path.suffix.lower() not in ['.pdf']:
                    return f"Unsupported file type: {file_path.suffix}", ""
                file_paths.append(file_path)
            
            # Process and index documents
            progress(0.3, desc="Processing documents...")
            result = self.orchestrator.process_and_index_documents(
                file_paths=file_paths,
                show_progress=False
            )
            
            self.current_doc_ids = result['document_ids']
            progress(1.0, desc="Complete!")
            
            # Format success message
            status = f"Successfully processed {result['documents_processed']} document(s)"
            
            details = f"""
**Processing Results:**
- Documents processed: {result['documents_processed']}
- Chunks indexed: {result['chunks_indexed']}
- Documents ready for analysis

**Uploaded Documents:**
"""
            
            for title in result['document_titles']:
                details += f"\n- {title}"
            
            log.success(f"Processed {result['documents_processed']} documents")
            
            return status, details
            
        except Exception as e:
            log.error("File processing failed", exception=e)
            return f"Error: {str(e)}", ""
    

    def clear_documents(self):
        """ Clear current documents """
        self.current_doc_ids = []
        # Optionally clear vector store
        self.orchestrator.retriever.vector_store._create_new_index()
        log.info("Cleared current documents")
        return "Documents cleared. Upload new documents to continue.", ""


    def execute_query(self, query, workflow_type, k, progress=gr.Progress()):
        """ Execute query with workflow type, k chunks and progress 
            and return a tuple of result, metadata, status """
        try:
            if not query or not query.strip():
                return "", "", "Please enter a question"
            
            log.info(f"Executing query: '{query[:50]}...'")
            progress(0.2, desc="Analyzing query...")
            
            # Map workflow selection
            workflow_map = {
                "Auto (Smart Routing)": None,
                "Summary": "SUMMARY",
                "Question Answering": "QUESTION",
                "Compare Documents": "COMPARE",
                "Synthesize Insights": "SYNTHESIS"
            }
            
            workflow = workflow_map.get(workflow_type)
            progress(0.5, desc="Retrieving relevant content...")
            
            # Execute workflow
            result = self.orchestrator.execute_workflow(
                query=query,
                workflow_type=workflow,
                k=k,
                doc_ids_filter=self.current_doc_ids if self.current_doc_ids else None
            )
            
            progress(1.0, desc="Complete!")
            
            if not result['success']:
                error_msg = result.get('error', 'Unknown error')
                return "", "", f"{error_msg}"

            answer = result['result']
            metadata = self._format_metadata(result)
            status = f"Query completed using {result.get('workflow_type', 'UNKNOWN')} workflow"
            log.success("Query executed successfully")
            
            return answer, metadata, status
            
        except Exception as e:
            log.error("Query execution failed", exception=e)
            return "", "", f"Error: {str(e)}"
    
    def _format_metadata(self, result):
        """ Format result metadata for display """
        metadata = f"**Workflow:** {result.get('workflow_type', 'N/A')}\n\n"
        
        if 'document_title' in result:
            metadata += f"**Document:** {result['document_title']}\n\n"
        
        if 'documents_compared' in result:
            metadata += f"**Documents Compared:**\n"
            for doc in result['documents_compared']:
                metadata += f"- {doc}\n"
            metadata += "\n"
        
        if 'documents_analyzed' in result:
            metadata += f"**Documents Analyzed:**\n"
            for doc in result['documents_analyzed']:
                metadata += f"- {doc}\n"
            metadata += "\n"
        
        if 'source_documents' in result:
            metadata += f"**Source Documents:**\n"
            for doc in result['source_documents']:
                metadata += f"- {doc}\n"
            metadata += "\n"
        
        if 'chunks_used' in result:
            metadata += f"**Chunks Used:** {result['chunks_used']}\n"
        
        return metadata
    
    def export_result(self, query, answer, metadata):
        """ Export query, answer and metadata to markdown file """
        try:
            if not answer:
                return None
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            content = f"""# ResearchMate Query Result

**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Query
{query}

## Answer
{answer}

## Metadata
{metadata}

---
*Generated by ResearchMate*
"""
            
            export_path = settings.OUTPUTS_DIR/f"result_{timestamp}.md"
            export_path.write_text(content, encoding='utf-8')
            log.info(f"Result exported to: {export_path}")
            return str(export_path)
            
        except Exception as e:
            log.error("Export failed", exception=e)
            return None
    
    def get_system_status(self):
        """ Get current system status and return formatted markdown string"""
        try:
            status = self.orchestrator.get_status()
            status_text = f"""
**System Status**

Documents Indexed: {status['documents_indexed']}

Chunks Indexed: {status['chunks_indexed']}

Embedding Model: {status['embedding_model']}

Agents Available: {len(status['agents_available'])}

**Available Workflows:**
- Summary Generation
- Question Answering
- Document Comparison
- Insight Synthesis
"""
            
            return status_text
            
        except Exception as e:
            log.error("Failed to get status", exception=e)
            return "Error getting status"
    
    def create_interface(self):
        """Create the Gradio interface."""
        
        # Custom CSS
        custom_css = """
        .header {
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        
        .header h1 {
            margin: 0;
            font-size: 2.5em;
        }
        
        .header p {
            margin: 10px 0 0 0;
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .section-header {
            background: #f0f2f6;
            padding: 10px;
            border-radius: 5px;
            margin: 10px 0;
            font-weight: bold;
        }
        
        .status-box {
            padding: 15px;
            border-radius: 8px;
            margin: 10px 0;
        }
        
        .success {
            background-color: #d4edda;
            border: 1px solid #c3e6cb;
            color: #155724;
        }
        
        .error {
            background-color: #f8d7da;
            border: 1px solid #f5c6cb;
            color: #721c24;
        }

        button[role="tab"] {
            font-weight: 700;
            font-size: 16px;
        }

        button[role="tab"][aria-selected="true"] {
            font-weight: 900;
            color: #764ba2;
        }
        """
        
        with gr.Blocks(
            theme=gr.themes.Soft(primary_hue="purple"),
            css=custom_css,
            title="ResearchMate"
        ) as app:
            
            # Header
            with gr.Row():
                gr.HTML("""
                    <div class="header">
                        <h1>🔬 ResearchMate</h1>
                        <p>Multi-Agent RAG System for Academic Researchs</p>
                    </div>
                """)
            
            # Main content
            with gr.Tabs():
                # Tab 1: Document Upload
                with gr.Tab("Upload Documents"):
                    gr.Markdown("### Upload Research Papers")
                    gr.Markdown("Upload PDF files to analyze. Multiple documents can be compared and synthesized.")
                    
                    with gr.Row():
                        with gr.Column(scale=2):
                            file_input = gr.File(
                                label="Upload PDF Documents",
                                file_count="multiple",
                                file_types=[".pdf"],
                                type="filepath"
                            )
                        
                        with gr.Column(scale=1):
                            upload_btn = gr.Button(
                                "Process Documents",
                                variant="primary",
                                size="lg"
                            )

                            clear_btn = gr.Button(
                                "Clear Documents",
                                variant="secondary",
                                size="lg"
                            )
                    
                    upload_status = gr.Textbox(
                        label="Status",
                        interactive=False,
                        lines=2
                    )
                    
                    upload_details = gr.Markdown(
                        label="Details"
                    )

                
                # Tab 2: Research Query
                with gr.Tab("Research Query"):
                    gr.Markdown("### Ask Questions About Your Documents")
                    
                    with gr.Row():
                        with gr.Column():
                            query_input = gr.Textbox(
                                label="Your Question",
                                placeholder="e.g., What are the main contributions of this paper?",
                                lines=3
                            )
                            
                            with gr.Row():
                                workflow_select = gr.Dropdown(
                                    choices=[
                                        "Auto (Smart Routing)",
                                        "Summary",
                                        "Question Answering",
                                        "Compare Documents",
                                        "Synthesize Insights"
                                    ],
                                    value="Auto (Smart Routing)",
                                    label="Workflow Type"
                                )
                                
                                k_slider = gr.Slider(
                                    minimum=3,
                                    maximum=10,
                                    value=5,
                                    step=1,
                                    label="Chunks to Retrieve"
                                )
                            
                            query_btn = gr.Button(
                                "Execute Query",
                                variant="primary",
                                size="lg"
                            )
                    
                    query_status = gr.Textbox(
                        label="Status",
                        interactive=False,
                        lines=1
                    )
                    
                    with gr.Row():
                        with gr.Column(scale=2):
                            answer_output = gr.Textbox(
                                label="Answer",
                                interactive=False,
                                lines=20
                            )
                        
                        with gr.Column(scale=1):
                            metadata_output = gr.Markdown(
                                label="Metadata"
                            )
                    
                    with gr.Row():
                        export_btn = gr.Button(
                            "Export Result",
                            size="sm"
                        )
                        export_output = gr.File(
                            label="Downloaded File"
                        )
                
                # Tab 3: System Status
                with gr.Tab("System Status"):
                    gr.Markdown("### System Information")
                    
                    status_output = gr.Markdown()
                    
                    refresh_btn = gr.Button(
                        "Refresh Status",
                        variant="secondary"
                    )
                
                # Tab 4: Help
                with gr.Tab("Help"):
                    gr.Markdown("""
                    ## How to Use ResearchMate
                    
                    ### 1. Upload Documents
                    - Go to the **Upload Documents** tab
                    - Select one or more PDF files
                    - Click **Process Documents**
                    - Wait for processing to complete
                    
                    ### 2. Ask Questions
                    - Go to the **Research Query** tab
                    - Enter your question
                    - Select a workflow type:
                        - **Auto**: Let AI choose the best workflow
                        - **Summary**: Get a document summary
                        - **Question Answering**: Get specific answers
                        - **Compare**: Compare multiple documents
                        - **Synthesize**: Combine insights from multiple papers
                    - Click **Execute Query**
                    
                    ### 3. Export Results
                    - After getting an answer, click **Export Result**
                    - Download the markdown file
                    
                    ### Workflows Explained
                    
                    **Summary**
                    - Best for: "Summarize this paper"
                    - Generates comprehensive overview
                    
                    **Question Answering**
                    - Best for: Specific factual questions
                    - Example: "What methodology was used?"
                    
                    **Compare Documents**
                    - Best for: Analyzing differences/similarities
                    - Requires 2+ documents
                    
                    **Synthesize Insights**
                    - Best for: Finding common themes
                    - Requires 2+ documents
                    
                    ### Tips
                    - Be specific in your questions
                    - Upload related documents for better comparison
                    - Use auto-routing if unsure which workflow to use
                    - Adjust "Chunks to Retrieve" for more/less context
                    
                    ### System Requirements
                    - Supported formats: PDF only
                    - Max file size: 50 MB per file
                    - Max files: 5 per upload
                    """)
            
            # Event handlers
            
            # Upload documents
            upload_btn.click(
                fn=self.process_uploaded_files,
                inputs=[file_input],
                outputs=[upload_status, upload_details]
            )
            
            # Clear documents
            clear_btn.click(
                fn=self.clear_documents,
                inputs=[],
                outputs=[upload_status, upload_details]
            )
            
            # Execute query
            query_btn.click(
                fn=self.execute_query,
                inputs=[query_input, workflow_select, k_slider],
                outputs=[answer_output, metadata_output, query_status]
            )
            
            # Export result
            def export_wrapper(query, answer, metadata):
                path = self.export_result(query, answer, metadata)
                return path
            
            export_btn.click(
                fn=export_wrapper,
                inputs=[query_input, answer_output, metadata_output],
                outputs=[export_output]
            )
            
            # Refresh status
            refresh_btn.click(
                fn=self.get_system_status,
                outputs=[status_output]
            )
            
            # Load status on startup
            app.load(
                fn=self.get_system_status,
                outputs=[status_output]
            )
        return app
    
    
    def launch(self, server_name=None, server_port=None, share=False):
        """ Launch the Gradio app with share, server_name and server_port configs """
        server_name = server_name or settings.APP_HOST
        server_port = server_port or settings.APP_PORT
        app = self.create_interface()
        log.info(f"Launching ResearchMate on {server_name}:{server_port}")
        app.launch(
            share=share,
            server_name=server_name,
            server_port=server_port,
            show_error=True
        )


def main():
    """ Main entry point """
    app = ResearchMateApp()
    app.launch(share=False)


if __name__ == "__main__":
    main()