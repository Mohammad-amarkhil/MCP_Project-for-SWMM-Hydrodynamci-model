import requests
from IPython.display import display, Markdown
import time

def run_swmm_simulation():
    BASE_URL = "http://localhost:6274"
    headers = {
        "Authorization": "Bearer f90c2de6519d5baf7f245e0f6aef6c9a103c67b6018ea039b085299fb6c4702a",
        "Content-Type": "application/json"
    }
    
    display(Markdown("### 🚀 Starting SWMM Simulation Request"))
    
    try:
        # Start the simulation
        start_time = time.time()
        response = requests.post(
            f"{BASE_URL}/tools/run-swmm-simulation/invoke",
            headers=headers,
            json={},
            timeout=60  # Increased timeout for long-running simulations
        )
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            display(Markdown(f"✅ **Success!** (Completed in {elapsed_time:.2f}s)"))
            display(Markdown(f"```json\n{response.text}\n```"))
            
            # If you want to pretty-print the JSON:
            try:
                result = response.json()
                display(Markdown("#### Simulation Results:"))
                display(Markdown(f"- **Status:** {result.get('status', 'N/A')}"))
                display(Markdown(f"- **Message:** {result.get('message', 'N/A')}"))
                display(Markdown(f"- **Output File:** `{result.get('output_file', 'N/A')}`"))
            except ValueError:
                display(Markdown("⚠️ **Warning:** Response is not valid JSON"))
                display(Markdown(f"```\n{response.text}\n```"))
                
        else:
            display(Markdown(f"⚠️ **Error {response.status_code}**"))
            display(Markdown(f"```\n{response.text}\n```"))
            
    except requests.exceptions.ConnectionError:
        display(Markdown("🔌 **Connection Failed** - Is the server running?"))
        display(Markdown(f"Check that the server is available at: `{BASE_URL}`"))
        
    except requests.exceptions.Timeout:
        display(Markdown("⏱️ **Request Timed Out** - Simulation may still be running"))
        display(Markdown("Try increasing the timeout or checking server logs"))
        
    except Exception as e:
        display(Markdown(f"❌ **Unexpected Error**: {str(e)}"))

# Run the simulation
run_swmm_simulation()