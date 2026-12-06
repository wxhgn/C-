#include <iostream>
#include <thread>
#include <grpcpp/grpcpp.h>
#include "llm_chat.grpc.pb.h"

using namespace grpc;
using namespace llm;

int main() {
    auto channel = CreateChannel("localhost:50051", InsecureChannelCredentials());
    std::unique_ptr<LlmChatService::Stub> stub(LlmChatService::NewStub(channel));

    ClientContext ctx;
    auto stream = stub->ChatStream(&ctx);

    // 接收协程：持续读取服务端流式返回
    std::thread recv_th([&](){
        ChatResponse rsp;
        while (stream->Read(&rsp)) {
            if (rsp.is_error()) {
                std::cerr << "\n[ERR] " << rsp.error_msg() << "\n";
                break;
            }
            if (rsp.is_end()) {
                std::cout << "\n--- end of reply ---\n> ";
                continue;
            }
            std::cout << rsp.piece();
            std::cout.flush();
        }
        Status st = stream->Finish();
        std::cerr << "\nstream finish: " << st.error_message() << "\n";
    });

    // 主线程：持续输入，发给服务端
    std::string input;
    std::cout << "> ";
    while (std::getline(std::cin, input)) {
        if (input == "exit") break;
        ChatRequest req;
        req.set_role("user");
        req.set_content(input);
        req.set_reset_session(false);
        req.set_temperature(0.8f);
        req.set_top_p(0.9f);
        req.set_max_predict(256);
        stream->Write(req);
        std::cout << "> ";
    }
    stream->WritesDone();
    recv_th.join();
    return 0;
}
