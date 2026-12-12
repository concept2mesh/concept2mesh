@tool
extends EditorScript

# Run in Godot 4 Editor: File -> Run (Ctrl+Shift+X)
func _run() -> void:
    for path in ["res://meadow_scene.glb", "res://lantern_prop.glb"]:
        var scene: PackedScene = load(path)
        if scene == null:
            push_error("Failed to load " + path)
            continue
        var root := scene.instantiate()
        print("=== ", path, " ===")
        _walk(root, 0)
        root.queue_free()

func _walk(node: Node, depth: int) -> void:
    var pad := "  ".repeat(depth)
    var extras = node.get_meta("extras", null)
    print(pad, node.name, " [", node.get_class(), "]", (" extras=" + str(extras)) if extras != null else "")
    for child in node.get_children():
        _walk(child, depth + 1)
