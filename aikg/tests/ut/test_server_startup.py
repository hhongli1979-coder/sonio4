"""Simple test to verify that the server can start without errors"""

import asyncio
import pytest
from ai_kernel_generator.server.main import app


@pytest.mark.level0
def test_server_startup():
    """Test that server components can be imported and initialized without errors"""
    print("Testing server startup...")
    
    # Check if app object exists and has expected attributes
    assert hasattr(app, 'routes'), "FastAPI app should have routes"
    assert hasattr(app, 'add_api_route'), "FastAPI app should have add_api_route method"
    
    # Check that expected routes are registered
    route_paths = [route.path for route in app.routes]
    expected_paths = [
        "/",
        "/api/v1/health", 
        "/api/v1/tasks/submit",
        "/api/v1/tasks/{task_id}/status",
        "/api/v1/tasks/{task_id}/result",
        "/api/v1/tasks/list"
    ]
    
    for path in expected_paths:
        assert path in route_paths, f"Expected route {path} not found in app routes"
        print(f"✓ Route {path} is registered")
    
    print("✓ Server startup test passed!")
    print(f"✓ Server has {len(app.routes)} routes registered")


if __name__ == "__main__":
    test_server_startup()
    print("\nServer is ready to run! To start the server, use:")
    print("  cd <your-aikg-path>")
    print("  source env.sh")
    print("  python -m ai_kernel_generator.server")