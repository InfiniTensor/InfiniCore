#include "infinicore/nn/module.hpp"

#include <cassert>
#include <stdexcept>

namespace {
struct Node : infinicore::nn::Module {
    using Module::add_module;
    using Module::register_parameter;
};
} // namespace

int main() {
    using namespace infinicore;
    const auto cpu = Device::cpu();
    auto zero = [&] { return nn::Parameter(Tensor::zeros({1}, DataType::F32, cpu)); };
    auto value = Tensor::ones({1}, DataType::F32, cpu);

    Node root;
    auto a = root.add_module("a", std::make_shared<Node>());
    auto ab = root.add_module("a.b", std::make_shared<Node>());
    auto empty = root.add_module("", std::make_shared<Node>());
    auto direct = root.register_parameter("a.b.weight", zero());
    auto shorter = a->register_parameter("b.weight", zero());
    auto longer = ab->register_parameter("weight", zero());
    auto plain = empty->register_parameter("single", zero());
    auto dotted = a->register_parameter("b.scale", zero());

    // A child key can also be a dotted direct key on a parent. Batch loading
    // must follow the same overwrite order as the flattened state dict.
    auto expected = root.state_dict().at("a.b.weight");
    root.load_parameters_no_sync({{"a.b.weight", value}, {"a.b.scale", value}, {"single", value}});
    for (auto tensor : {direct, shorter, longer}) {
        auto actual = *reinterpret_cast<float *>(tensor->data());
        assert(actual == (tensor->data() == expected->data() ? 1.0f : 0.0f));
    }
    assert(*reinterpret_cast<float *>(plain->data()) == 1.0f);
    assert(*reinterpret_cast<float *>(dotted->data()) == 1.0f);

    root.load_parameters_no_sync({{"a.b.missing", value}}, false);
    try {
        root.load_parameters_no_sync({{"a.b.missing", value}}, true);
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("a.b.missing") != std::string::npos);
    }
}
