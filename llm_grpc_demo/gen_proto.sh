#!/bin/bash
set -e

PROTO_FILE="llm_chat.proto"

echo "Generating protobuf cpp code..."
protoc --cpp_out=. "${PROTO_FILE}"

echo "Generating grpc cpp code..."
protoc --grpc_out=. --plugin=protoc-gen-grpc=$(which grpc_cpp_plugin) "${PROTO_FILE}"

echo "Done! Generated files:"
ls llm_chat*.{h,cc}
