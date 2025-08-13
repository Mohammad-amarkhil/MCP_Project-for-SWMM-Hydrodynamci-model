from setuptools import setup, find_packages

setup(
    name="mcp_server",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "pyswmm",       # If you use SWMM
        "uvicorn",      # If running a web server
        "fastapi",      # If using FastAPI (common for MCP)
        # Add other dependencies here
    ],
    entry_points={
        "console_scripts": [
            "mcp-server=mcp_server.main:main",  # Only if you have a main() function
        ],
    },
)