"""
AIKG Client-Server Architecture Example
======================================

This example demonstrates how to use the AIKG Client-Server architecture.
Supports both normal workflow and evolve process.
"""

from ai_kernel_generator.client.aikg_client import AIKGClient
import os
import sys


def example_normal_process():
    """Example of using normal workflow process"""
    print("\n" + "=" * 60)
    print("Example 1: Normal Workflow Process")
    print("=" * 60)
    
    # Example task description in benchmark format
    task_desc = """
import torch
import torch.nn as nn
import torch_npu


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


batch_size = 16
dim = 16384


def get_inputs():
    x = torch.randn(batch_size, dim, dtype=torch.float16, device='npu')
    return [x]


def get_init_inputs():
    return []
"""

    print("Step 1: Initialize the AIKG Client")
    print("-" * 35)
    
    # Initialize client - update this to your actual server address
    server_url = os.getenv("AIKG_SERVER_URL", "http://localhost:8777")
    client = AIKGClient(server_url)
    
    print(f"Client initialized with server URL: {server_url}")
    
    print("\nStep 2: Perform health check")
    print("-" * 27)
    
    try:
        health = client.health_check()
        print(f"Server health: {health}")
    except Exception as e:
        print(f"Health check failed: {e}")
        print("Make sure the AIKG server is running!")
        return
    
    print("\nStep 3: Submit a task with normal workflow")
    print("-" * 40)
    
    try:
        task_id = client.submit_task(
            op_name="relu_example",
            task_desc=task_desc,
            dsl="triton", 
            framework="torch",
            backend="ascend",
            arch="ascend910b4",
            device_id=0,  # Use device 0
            workflow="default_workflow",  # Uses designer -> coder -> verifier workflow
            process_type="normal"  # Use normal workflow (this is the default)
        )
        
        print(f"✓ Task submitted successfully!")
        print(f"  Task ID: {task_id}")
        print(f"  Operation: ReLU kernel generation")
        print(f"  Process Type: normal (default workflow)")
        print(f"  Workflow: default_workflow (designer -> coder -> verifier)")
        
        print("\nStep 4: Wait for task completion")
        print("-" * 32)
        
        print("Waiting for server to complete the task...")
        print("(This may take several minutes depending on LLM response time)")
        
        # Wait for completion with a timeout of 30 minutes
        result = client.wait_for_completion(
            task_id, 
            timeout=1800,      # 30 minutes timeout
            poll_interval=10   # Check every 10 seconds
        )
        
        print("✓ Task completed successfully!")
        
        print("\nStep 5: Display results")
        print("-" * 21)
        
        print("Result Summary:")
        print(f"  Process Type: {result.get('process_type', 'normal')}")
        print(f"  Op Name: {result.get('op_name', 'N/A')}")
        print(f"  Success: {result.get('success', False)}")
        print(f"  Verifier Result: {result.get('verifier_result', False)}")
        
        if result.get('profile'):
            profile = result['profile']
            print(f"  Performance:")
            print(f"    Gen Time: {profile.get('gen_time', 'N/A'):.2f}us")
            print(f"    Base Time: {profile.get('base_time', 'N/A'):.2f}us")
            print(f"    Speedup: {profile.get('speedup', 'N/A'):.2f}x")
        
        if result.get('verifier_error') and not result.get('success', False):
            print(f"\n  Error Log (first 500 chars):")
            print(f"    {result['verifier_error'][:500]}")
        
        print(f"\nStorage directory: {result.get('storage_dir', 'N/A')}")
        
    except TimeoutError as e:
        print(f"✗ Task timed out: {e}")
    except Exception as e:
        print(f"✗ Error during task execution: {e}")
        import traceback
        traceback.print_exc()


def example_evolve_process():
    """Example of using evolve process"""
    print("\n" + "=" * 60)
    print("Example 2: Evolve Process")
    print("=" * 60)
    
    # Example task description in benchmark format
    task_desc = """
import torch
import torch.nn as nn
import torch_npu


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


batch_size = 16
dim = 16384


def get_inputs():
    x = torch.randn(batch_size, dim, dtype=torch.float16, device='npu')
    return [x]


def get_init_inputs():
    return []
"""

    print("Step 1: Initialize the AIKG Client")
    print("-" * 35)
    
    # Initialize client - update this to your actual server address
    server_url = os.getenv("AIKG_SERVER_URL", "http://localhost:8777")
    client = AIKGClient(server_url)
    
    print(f"Client initialized with server URL: {server_url}")
    
    print("\nStep 2: Perform health check")
    print("-" * 27)
    
    try:
        health = client.health_check()
        print(f"Server health: {health}")
    except Exception as e:
        print(f"Health check failed: {e}")
        print("Make sure the AIKG server is running!")
        return
    
    print("\nStep 3: Submit a task with evolve process")
    print("-" * 40)
    
    try:
        task_id = client.submit_task(
            op_name="relu_example_evolve",
            task_desc=task_desc,
            dsl="triton", 
            framework="torch",
            backend="ascend",
            arch="ascend910b4",
            device_id=0,  # Use device 0
            process_type="evolve"  # Use evolve process (all evolve parameters are configured on server side)
        )
        
        print(f"✓ Task submitted successfully!")
        print(f"  Task ID: {task_id}")
        print(f"  Operation: ReLU kernel generation with evolution")
        print(f"  Process Type: evolve")
        print(f"  Note: Evolve parameters (max_rounds, parallel_num, etc.) are configured on server side")
        
        print("\nStep 4: Wait for task completion")
        print("-" * 32)
        
        print("Waiting for server to complete the evolve process...")
        print("(This may take much longer than normal process due to multiple rounds)")
        
        # Wait for completion with a longer timeout for evolve process
        result = client.wait_for_completion(
            task_id, 
            timeout=3600,     # 1 hour timeout for evolve process
            poll_interval=10  # Check every 10 seconds
        )
        
        print("✓ Task completed successfully!")
        
        print("\nStep 5: Display results")
        print("-" * 21)
        
        print("Result Summary:")
        print(f"  Process Type: {result.get('process_type', 'evolve')}")
        print(f"  Op Name: {result.get('op_name', 'N/A')}")
        print(f"  Success: {result.get('success', False)}")
        
        # Display evolve-specific results
        if result.get('statistics'):
            stats = result['statistics']
            print(f"  Evolution Statistics:")
            print(f"    Total Tasks: {stats.get('total_tasks', 'N/A')}")
            print(f"    Successful Tasks: {stats.get('successful_tasks', 'N/A')}")
            print(f"    Success Rate: {stats.get('success_rate', 'N/A'):.2%}")
        
        if result.get('best_implementation'):
            best_impl = result['best_implementation']
            print(f"  Best Implementation:")
            print(f"    Verifier Result: {best_impl.get('task_info', {}).get('verifier_result', False)}")
        
        if result.get('verifier_result'):
            print(f"  Verifier Result: {result.get('verifier_result', False)}")
        
        if result.get('profile'):
            profile = result['profile']
            print(f"  Performance:")
            print(f"    Gen Time: {profile.get('gen_time', 'N/A'):.2f}us")
            print(f"    Base Time: {profile.get('base_time', 'N/A'):.2f}us")
            print(f"    Speedup: {profile.get('speedup', 'N/A'):.2f}x")
        
        if result.get('verifier_error') and not result.get('success', False):
            print(f"\n  Error Log (first 500 chars):")
            print(f"    {result['verifier_error'][:500]}")
        
        print(f"\nStorage directory: {result.get('storage_dir', 'N/A')}")
        
    except TimeoutError as e:
        print(f"✗ Task timed out: {e}")
    except Exception as e:
        print(f"✗ Error during task execution: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main example function - demonstrates both normal and evolve processes"""
    import sys
    
    # Check command line arguments
    process_type = None
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg in ['--normal', '-n']:
            process_type = "normal"
        elif arg in ['--evolve', '-e']:
            process_type = "evolve"
        elif arg in ['--usage', '-h', '--help']:
            show_usage()
            return
        else:
            print(f"Unknown argument: {arg}")
            print("Usage: python client_server_example.py [--normal|--evolve|--usage]")
            return
    
    print("AIKG Client-Server Architecture Example")
    print("=" * 60)
    print("This example demonstrates both normal workflow and evolve process")
    print("=" * 60)
    
    # Run examples based on command line argument or user choice
    if process_type == "normal":
        example_normal_process()
    elif process_type == "evolve":
        example_evolve_process()
    else:
        # Default: run both, ask user which to run
        print("\nYou can specify which example to run:")
        print("  --normal or -n : Run normal workflow example")
        print("  --evolve or -e : Run evolve process example")
        print("  (No argument)   : Run both examples interactively")
        print()
        
        # Run normal process example
        example_normal_process()
        
        # Ask user if they want to run evolve process example
        print("\n" + "=" * 60)
        response = input("\nDo you want to run the evolve process example? (y/n): ")
        if response.lower() in ['y', 'yes']:
            example_evolve_process()
        else:
            print("\nSkipping evolve process example.")
            print("You can run it later by:")
            print("  python examples/client_server_example.py --evolve")
    
    print("\n" + "=" * 60)
    print("Examples completed!")


def show_usage():
    """Show usage instructions"""
    print("AIKG Client-Server Usage")
    print("=" * 60)
    print()
    print("1. Start the server:")
    print("   cd <your-aikg-path>")
    print("   source env.sh")
    print("   python -m ai_kernel_generator.server")
    print()
    print("   Or with custom port:")
    print("   python -m ai_kernel_generator.server --port 8777")
    print()
    print("2. Run this client example:")
    print("   # Run normal workflow example:")
    print("   python examples/client_server_example.py --normal")
    print("   # Or use -n:")
    print("   python examples/client_server_example.py -n")
    print()
    print("   # Run evolve process example:")
    print("   python examples/client_server_example.py --evolve")
    print("   # Or use -e:")
    print("   python examples/client_server_example.py -e")
    print()
    print("   # Run interactively (asks which example to run):")
    print("   python examples/client_server_example.py")
    print()
    print("3. Or use the client in your own code:")
    print()
    print("   # Normal workflow:")
    print("   from ai_kernel_generator.client.aikg_client import AIKGClient")
    print("   client = AIKGClient('http://your-server:8777')")
    print("   task_id = client.submit_task(")
    print("       op_name='relu',")
    print("       task_desc=task_desc,")
    print("       dsl='triton',")
    print("       framework='torch',")
    print("       backend='ascend',")
    print("       arch='ascend910b4',")
    print("       process_type='normal',  # or omit, defaults to 'normal'")
    print("       workflow='default_workflow'  # optional")
    print("   )")
    print("   result = client.wait_for_completion(task_id)")
    print()
    print("   # Evolve process:")
    print("   task_id = client.submit_task(")
    print("       op_name='relu',")
    print("       task_desc=task_desc,")
    print("       dsl='triton',  # Server will use vllm_triton_evolve_config.yaml")
    print("       framework='torch',")
    print("       backend='ascend',")
    print("       arch='ascend910b4',")
    print("       process_type='evolve'")
    print("       # Note: Evolve parameters are configured on server side")
    print("   )")
    print("   result = client.wait_for_completion(task_id, timeout=3600)")
    print()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] in ["--usage", "-h", "--help"]:
        show_usage()
    else:
        main()