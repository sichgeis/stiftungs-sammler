import os
import json
import tiktoken
import matplotlib.pyplot as plt
import numpy as np
from pymongo import MongoClient
from datetime import datetime
from dotenv import load_dotenv
from logger_config import logger

# Load environment variables
load_dotenv()

class TokenCounter:
    def __init__(self, output_dir=None):
        # MongoDB setup with authentication
        mongo_uri = os.getenv('MONGODB_URI', 'mongodb://localhost:27017')
        mongo_username = os.getenv('MONGO_INITDB_ROOT_USERNAME')
        mongo_password = os.getenv('MONGO_INITDB_ROOT_PASSWORD')
        
        self.output_dir = output_dir or os.path.join(os.getcwd(), 'token_counts')
        os.makedirs(self.output_dir, exist_ok=True)
        self.encoding = tiktoken.get_encoding("cl100k_base")  # GPT-4 encoding
        
        try:
            self.mongo_client = MongoClient(
                mongo_uri,
                username=mongo_username,
                password=mongo_password,
                authSource='admin',
                serverSelectionTimeoutMS=5000  # 5 second timeout
            )
            # Test the connection
            self.mongo_client.server_info()
            self.db = self.mongo_client['stiftungs_sammler']
            self.extract_results_collection = self.db['extract_results']
            
            # Create indexes if they don't exist
            self.extract_results_collection.create_index([('name', 1)])
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
        
    def count_tokens_in_text(self, text):
        """Count tokens in a given text string."""
        return len(self.encoding.encode(text))
    
    def process_foundation_data(self, foundation_doc):
        """Process a single foundation document from MongoDB and count tokens in its content."""
        try:
            name = foundation_doc.get('name', 'unknown')
            display_name = foundation_doc.get('display_name', name)
            
            total_tokens = 0
            url_tokens = []
            doc_updated = False
            
            # Process standard results if available
            standard_results = foundation_doc.get('standard_results', [])
            for result in standard_results:
                url = result.get('url', 'unknown')
                content = result.get('content', '')
                
                # Skip token counting if already counted
                if 'token_count' in result:
                    tokens = result['token_count']
                else:
                    tokens = self.count_tokens_in_text(content)
                    # Update the result with token count
                    result['token_count'] = tokens
                    doc_updated = True
                
                total_tokens += tokens
                url_tokens.append({
                    'url': url,
                    'tokens': tokens,
                    'type': 'standard'
                })
            
            # Process project results if available
            project_results = foundation_doc.get('project_results', [])
            for result in project_results:
                url = result.get('url', 'unknown')
                content = result.get('content', '')
                
                # Skip token counting if already counted
                if 'token_count' in result:
                    tokens = result['token_count']
                else:
                    tokens = self.count_tokens_in_text(content)
                    # Update the result with token count
                    result['token_count'] = tokens
                    doc_updated = True
                
                total_tokens += tokens
                url_tokens.append({
                    'url': url,
                    'tokens': tokens,
                    'type': 'project'
                })
            
            # Update the MongoDB document if changes were made
            if doc_updated:
                update_data = {}
                if standard_results:
                    update_data['standard_results'] = standard_results
                if project_results:
                    update_data['project_results'] = project_results
                    
                if update_data:
                    self.extract_results_collection.update_one(
                        {"_id": foundation_doc["_id"]},
                        {"$set": update_data}
                    )
                    logger.info(f"Updated token counts in MongoDB for foundation: {name}")
                
            return {
                'name': name,
                'display_name': display_name,
                'total_tokens': total_tokens,
                'url_breakdown': url_tokens,
                'updated': doc_updated
            }
        except Exception as e:
            logger.error(f"Error processing foundation {foundation_doc.get('name', 'unknown')}: {str(e)}")
            return {
                'name': foundation_doc.get('name', 'unknown'),
                'total_tokens': 0,
                'error': str(e)
            }
    
    def plot_cumulative_distribution(self, token_counts):
        """Generate a cumulative cost distribution chart and return percentile data."""
        # Sort token counts in ascending order
        sorted_counts = sorted(token_counts)
        
        # Calculate cumulative sum
        cumulative = np.cumsum(sorted_counts)
        
        # Calculate percentiles
        percentiles = np.linspace(0, 100, len(sorted_counts))
        
        # Create figure and plot
        plt.figure(figsize=(12, 6))
        
        # Plot cumulative distribution
        plt.plot(percentiles, cumulative, 'b-', linewidth=2)
        
        # Add labels and title
        plt.xlabel('Percentile of Documents')
        plt.ylabel('Cumulative Token Count')
        plt.title('Cumulative Token Distribution Across Documents')
        
        # Add grid
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # Calculate key percentiles (25%, 50%, 75%, 90%, 95%, 99%)
        key_percentiles = [25, 50, 75, 90, 95, 99]
        percentile_data = {}
        
        for p in key_percentiles:
            idx = int(p * len(sorted_counts) / 100)
            if idx < len(cumulative):
                plt.axvline(x=p, color='r', linestyle='--', alpha=0.5)
                plt.text(p + 1, cumulative[idx] * 0.5, f'{p}%: {cumulative[idx]:,} tokens', 
                        verticalalignment='center')
                percentile_data[p] = {
                    'cumulative_tokens': cumulative[idx],
                    'max_token_count': sorted_counts[idx] if idx < len(sorted_counts) else 0
                }
        
        # Add total tokens annotation
        plt.text(50, cumulative[-1] * 0.9, f'Total: {cumulative[-1]:,} tokens', 
                 fontsize=12, ha='center', bbox=dict(facecolor='white', alpha=0.8))
        
        # Save plot to file
        plot_path = os.path.join(self.output_dir, 'token_distribution.png')
        plt.savefig(plot_path)
        plt.close()
        
        print(f"\nCumulative distribution chart saved to: {plot_path}")
        
        # Return percentile data and total
        percentile_data['total'] = cumulative[-1] if len(cumulative) > 0 else 0
        return percentile_data
    
    def generate_percentile_table(self, percentile_data):
        """Generate and print a table of percentile distribution."""
        # Key percentiles to display
        key_percentiles = [50, 75, 90, 95, 99]
        total = percentile_data.get('total', 0)
        token_cost_per_million = float(os.getenv('TOKEN_COST_PER_MILLION', 1.10))
        total_cost = (total / 1_000_000) * token_cost_per_million
        
        # Print table header
        print("\nCumulative Token Distribution Table:")
        print("-" * 150)
        print(f"{'Percentile':^10} | {'Cumulative Tokens':^15} | {'% of Total':^10} | {'Token Cost ($1.10/1M)':^15} | {'Max Token Count':^20} | {'Info Loss %':^10} | {'Cost Savings Ratio':^15}")
        print("-" * 150)
        
        # Print each percentile row
        for p in key_percentiles:
            if p in percentile_data and isinstance(percentile_data[p], dict):
                cumulative_tokens = percentile_data[p]['cumulative_tokens']
                max_token_count = percentile_data[p]['max_token_count']
                percent_of_total = (cumulative_tokens / total) * 100 if total > 0 else 0
                token_cost_per_million = float(os.getenv('TOKEN_COST_PER_MILLION', 1.10))
                cost_estimate = (cumulative_tokens / 1_000_000) * token_cost_per_million
                info_loss = 100 - p  # Assuming equal information distribution across documents
                
                # Calculate cost savings
                cost_savings = total_cost - cost_estimate
                cost_savings_percent = (cost_savings / total_cost) * 100 if total_cost > 0 else 0
                
                # Calculate a more meaningful efficiency ratio: % of tokens saved vs % of documents removed
                # Formula: (% tokens saved) / (% documents removed)
                # This represents how much token reduction you get per document removed
                tokens_saved_percent = 100 - percent_of_total
                docs_removed_percent = info_loss  # Same as documents removed
                
                # Avoid division by zero
                cost_info_ratio = tokens_saved_percent / docs_removed_percent if docs_removed_percent > 0 else 0
                
                # Store the calculated values in the percentile data
                if isinstance(percentile_data[p], dict):
                    percentile_data[p]['cost_savings_percent'] = cost_savings_percent
                    percentile_data[p]['tokens_saved_percent'] = tokens_saved_percent
                    percentile_data[p]['docs_removed_percent'] = docs_removed_percent
                    percentile_data[p]['cost_info_ratio'] = cost_info_ratio
                
                print(f"{p:^10} | {cumulative_tokens:^15,} | {percent_of_total:^10.2f} | ${cost_estimate:^14.2f} | {max_token_count:^20,} | {info_loss:^10.2f} | {cost_info_ratio:^15.3f}")
        
        # Print total row
        print("-" * 150)
        print(f"{'Total':^10} | {total:^15,} | {100:^10.2f} | ${total_cost:^14.2f} | {'N/A':^20} | {0:^10.2f} | {'N/A':^15}")
        print("-" * 150)
    
    def process_all(self):
        """Process all foundation documents in MongoDB extract_results collection."""
        # Initialize variables with default values to avoid undefined variable errors
        results = []
        total_tokens = 0
        all_url_tokens = []
        document_token_counts = []
        docs_updated = 0
        standard_url_count = 0
        project_url_count = 0
        standard_token_count = 0
        project_token_count = 0
        
        try:
            # Get all foundation documents from MongoDB
            foundation_docs = list(self.extract_results_collection.find())
            
            if not foundation_docs:
                logger.error("No foundation documents found in MongoDB")
                return
            
            logger.info(f"Found {len(foundation_docs)} foundation documents in MongoDB")
            
            for foundation_doc in foundation_docs:
                result = self.process_foundation_data(foundation_doc)
                results.append(result)
                doc_tokens = result.get('total_tokens', 0)
                total_tokens += doc_tokens
                document_token_counts.append(doc_tokens)
                
                # Count updated documents
                if result.get('updated', False):
                    docs_updated += 1
                
                # Collect URL token counts
                if 'url_breakdown' in result:
                    all_url_tokens.extend(result['url_breakdown'])
                    
        except Exception as e:
            logger.error(f"Error processing foundation documents: {str(e)}")
            return
        
        # Count standard and project URLs separately
        for item in all_url_tokens:
            if item.get('type') == 'standard':
                standard_url_count += 1
                standard_token_count += item.get('tokens', 0)
            elif item.get('type') == 'project':
                project_url_count += 1
                project_token_count += item.get('tokens', 0)

        # Aggregate tokens by URL across all files
        url_totals = {}
        url_types = {}
        for item in all_url_tokens:
            url = item['url']
            tokens = item['tokens']
            url_type = item.get('type', 'unknown')

            if url in url_totals:
                url_totals[url] += tokens
            else:
                url_totals[url] = tokens
                url_types[url] = url_type

        # Sort URLs by token count
        sorted_urls = sorted(url_totals.items(), key=lambda x: x[1], reverse=True)

        # Print results
        print("\nToken Count Results:")
        print("-" * 80)
        for result in results:
            if 'error' in result:
                print(f"{result['name']}: ERROR - {result['error']}")
            else:
                updated_marker = " (updated)" if result.get('updated', False) else ""
                print(f"{result['name']}: {result.get('total_tokens', 0):,} tokens{updated_marker}")
        print("-" * 80)
        print(f"Total tokens across all documents: {total_tokens:,}")
        print(f"Standard URLs: {standard_url_count} URLs with {standard_token_count:,} tokens")
        print(f"Project URLs: {project_url_count} URLs with {project_token_count:,} tokens")
        print(f"Updated token counts in {docs_updated} documents")

        print("\nToken Count by URL (Top 10):")
        print("-" * 80)
        for url, count in sorted_urls[:10]:
            url_type = url_types.get(url, 'unknown')
            print(f"{url} ({url_type}): {count:,} tokens")
        print("-" * 80)

        # Generate and save cumulative distribution chart and get percentile data
        percentile_data = self.plot_cumulative_distribution(document_token_counts)

        # Generate and print percentile table
        self.generate_percentile_table(percentile_data)

        # Save token distribution summary
        summary_path = os.path.join(self.output_dir, 'token_summary.json')

        # Convert any NumPy values to standard Python types
        def convert_to_serializable(obj):
            if isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_serializable(x) for x in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj

        # Create a serializable summary
        summary = {
            'total_tokens': int(total_tokens),  # Ensure int
            'total_documents': len(results),
            'updated_documents': docs_updated,
            'standard_tokens': int(standard_token_count),
            'project_tokens': int(project_token_count),
            'standard_url_count': standard_url_count,
            'project_url_count': project_url_count,
            'url_token_counts': {k: {'count': int(v), 'type': url_types.get(k, 'unknown')} for k, v in dict(sorted_urls).items()},  # Include type information
            'percentile_data': convert_to_serializable(percentile_data),
            'timestamp': datetime.now().isoformat()
        }

        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Token summary saved to: {summary_path}")

        return results