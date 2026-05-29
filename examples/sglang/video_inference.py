import requests
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the model")
    parser.add_argument("--path_to_video", type=str, required=True,
                        help="Path to the video file")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save profiling trace")
    parser.add_argument("--max_tokens", type=int, default=300,
                        help="Maximum tokens to generate")
    
    args = parser.parse_args()

    url = "http://localhost:30000/v1/chat/completions"
    base = "http://localhost:30000"

    data = {
        "model": args.model_path,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is happening in this video?"},
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": f"file://{args.path_to_video}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": args.max_tokens,
    }

    # Start profiling
    requests.post(f"{base}/start_profile", json={
        "output_dir": args.output_dir,
        "activities": ["GPU"]
    })

    # Send request
    response = requests.post(url, json=data)
    
    print(response.text)

    # Stop profiling
    requests.post(f"{base}/stop_profile")
    print(f"Trace saved to {args.output_dir}")


if __name__ == "__main__":
    main()
