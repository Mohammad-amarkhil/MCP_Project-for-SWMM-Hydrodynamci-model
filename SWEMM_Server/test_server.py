from mcp.server.fastmcp import FastMCP

app = FastMCP("Test SWMM Tool Server", transport="http")
app._port = 6274  # optional

@app.tool()
def hello_world() -> dict:
    print(">>> Tool 'hello_world' was invoked")
    return {"message": "Hello from FastMCP"}

if __name__ == "__main__":
    print(">>> Starting basic test FastMCP server")
    app.run()  # ✅ Just call this – no uvicorn needed

