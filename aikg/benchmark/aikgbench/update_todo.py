import sys

def update_todo(file_path, processed_file):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    with open(file_path, 'w') as f:
        for line in lines:
            if line.strip() != processed_file:
                f.write(line)
    
    print(f"Updated TODO list, removed: {processed_file}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python update_todo.py <todo_file> <processed_file>")
        sys.exit(1)
    
    update_todo(sys.argv[1], sys.argv[2])