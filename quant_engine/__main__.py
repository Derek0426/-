import argparse
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description="Synthetic offline portfolio research")
    parser.add_argument("action",choices=["demo","serve"],nargs="?",default="demo")
    parser.add_argument("--out",type=Path,default=Path("results")/"quant")
    parser.add_argument("--port",type=int,default=8765)
    args=parser.parse_args()
    if args.action=="serve":
        import uvicorn
        uvicorn.run("quant_engine.api:app",host="127.0.0.1",port=args.port,access_log=False)
    else:
        from .report import export
        path=export(args.out)
        print("Synthetic Demo Data | report:",(path/"report.html").resolve())
        print("Offline results and OpenAPI schema:",path.resolve())


if __name__=="__main__":
    main()
