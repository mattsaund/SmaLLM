/*
 * stale.c: a fault of the Raspberry Pi 5's graphics driver, with as few steps as possible. Nothing of SmaLLM is in here.
 *
 *   gcc -O2 -Wall -Wextra -o stale stale.c -lvulkan
 *
 * There are two blocks of memory, A and B. The program for the graphics chip adds 1 to a number in block A. It never uses
 * block B.
 *
 *   ./stale            run the program, free block B, run the program again
 *   ./stale keep       the same, but block B is not freed
 *   ./stale record     the same, but the program is recorded again after block B was freed (what SmaLLM does)
 *   ./stale replace    the same, but a new block is made after block B was freed
 *
 * What to expect if the driver goes on naming the freed block: only the first of the four fails. In the last one the new
 * block gets the number that block B had, so the number exists again and the kernel has nothing to refuse.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

/* The program for the graphics chip:
 *
 *   layout(buffer_reference, std430, buffer_reference_align = 4) buffer Number { uint value; };
 *   layout(push_constant) uniform Where { Number number; };
 *   void main() { number.value += 1; }
 */
static const uint32_t ADD[] = {
    0x07230203, 0x00010500, 0x0008000b, 0x00000019, 0x00000000, 0x00020011, 0x00000001, 0x00020011, 0x000014e3, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001, 0x0006000f, 0x00000005,
    0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
    0x00030003, 0x00000002, 0x000001cc, 0x00070004, 0x455f4c47, 0x625f5458, 0x65666675, 0x65725f72, 0x65726566, 0x0065636e,
    0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00040005, 0x00000007, 0x72656857, 0x00000065, 0x00050006, 0x00000007,
    0x00000000, 0x626d756e, 0x00007265, 0x00040005, 0x00000009, 0x626d754e, 0x00007265, 0x00050006, 0x00000009, 0x00000000,
    0x756c6176, 0x00000065, 0x00030005, 0x0000000b, 0x00000000, 0x00030047, 0x00000007, 0x00000002, 0x00050048, 0x00000007,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000009, 0x00000002, 0x00050048, 0x00000009, 0x00000000, 0x00000023,
    0x00000000, 0x00040047, 0x00000018, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030027, 0x00000006, 0x000014e5, 0x0003001e, 0x00000007, 0x00000006, 0x00040015, 0x00000008, 0x00000020, 0x00000000,
    0x0003001e, 0x00000009, 0x00000008, 0x00040020, 0x00000006, 0x000014e5, 0x00000009, 0x00040020, 0x0000000a, 0x00000009,
    0x00000007, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000009, 0x00040015, 0x0000000c, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000c, 0x0000000d, 0x00000000, 0x00040020, 0x0000000e, 0x00000009, 0x00000006, 0x0004002b, 0x00000008, 0x00000011,
    0x00000001, 0x00040020, 0x00000012, 0x000014e5, 0x00000008, 0x00040017, 0x00000017, 0x00000008, 0x00000003, 0x0006002c,
    0x00000017, 0x00000018, 0x00000011, 0x00000011, 0x00000011, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x00050041, 0x0000000e, 0x0000000f, 0x0000000b, 0x0000000d, 0x0004003d, 0x00000006, 0x00000010,
    0x0000000f, 0x00050041, 0x00000012, 0x00000013, 0x00000010, 0x0000000d, 0x0006003d, 0x00000008, 0x00000014, 0x00000013,
    0x00000002, 0x00000004, 0x00050080, 0x00000008, 0x00000015, 0x00000014, 0x00000011, 0x00050041, 0x00000012, 0x00000016,
    0x00000010, 0x0000000d, 0x0005003e, 0x00000016, 0x00000015, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
};

struct block { VkBuffer buffer; VkDeviceMemory memory; VkDeviceAddress address; uint32_t *seen; };

static VkPhysicalDevice card;
static VkDevice device;
static VkQueue queue;
static VkPipelineLayout layout;
static VkPipeline program;
static VkCommandBuffer commands;
static VkFence fence;

static const char *in_words(VkResult result)
{
    switch (result) {
    case VK_SUCCESS: return "all right";
    case VK_ERROR_DEVICE_LOST: return "FAILED, the graphics device is lost (VK_ERROR_DEVICE_LOST)";
    case VK_TIMEOUT: return "FAILED, it did not finish";
    default: return "FAILED";
    }
}

static void must(VkResult result, const char *what)
{
    if (result != VK_SUCCESS) {
        fprintf(stderr, "%s: %s (%d)\n", what, in_words(result), (int)result);
        exit(2);
    }
}

/* A block of memory that programs can reach by its address, and that the processor sees too. */
static struct block make_block(VkDeviceSize size)
{
    struct block made = {0};
    const VkMemoryPropertyFlags wanted = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkBufferCreateInfo buffer = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateFlagsInfo by_address = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo memory = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &by_address};
    VkBufferDeviceAddressInfo where = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    VkPhysicalDeviceMemoryProperties kinds;
    VkMemoryRequirements needs;
    void *seen;
    uint32_t i;
    must(vkCreateBuffer(device, &buffer, NULL, &made.buffer), "vkCreateBuffer");
    vkGetBufferMemoryRequirements(device, made.buffer, &needs);
    vkGetPhysicalDeviceMemoryProperties(card, &kinds);
    for (i = 0; i < kinds.memoryTypeCount; i++) {
        if (((needs.memoryTypeBits >> i) & 1u) && ((kinds.memoryTypes[i].propertyFlags & wanted) == wanted)) {
            break;
        }
    }
    memory.allocationSize = needs.size;
    memory.memoryTypeIndex = i;
    must(vkAllocateMemory(device, &memory, NULL, &made.memory), "vkAllocateMemory");
    must(vkBindBufferMemory(device, made.buffer, made.memory, 0), "vkBindBufferMemory");
    must(vkMapMemory(device, made.memory, 0, VK_WHOLE_SIZE, 0, &seen), "vkMapMemory");
    memset(seen, 0, (size_t)size);
    where.buffer = made.buffer;
    made.address = vkGetBufferDeviceAddress(device, &where);
    made.seen = seen;
    return made;
}

static void free_block(struct block *block)
{
    vkDestroyBuffer(device, block->buffer, NULL);
    vkFreeMemory(device, block->memory, NULL);
}

/* Opens the first graphics device that has what this needs. */
static void open_device(VkInstance instance, VkCommandPool *pool)
{
    VkPhysicalDevice cards[8];
    VkPhysicalDeviceProperties about;
    VkPhysicalDeviceVulkan12Features features = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .bufferDeviceAddress = VK_TRUE};
    VkQueueFamilyProperties families[16];
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queues = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
        .pQueuePriorities = &priority};
    VkDeviceCreateInfo made = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &features, .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queues};
    VkCommandPoolCreateInfo pools = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    uint32_t count = 8, family = 0;
    VkResult found = vkEnumeratePhysicalDevices(instance, &count, cards);
    if (((found != VK_SUCCESS) && (found != VK_INCOMPLETE)) || (count == 0u)) {
        fprintf(stderr, "no graphics device found\n");
        exit(2);
    }
    card = cards[0];
    vkGetPhysicalDeviceProperties(card, &about);
    printf("Graphics device: %s\n", about.deviceName);
    count = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(card, &count, families);
    while ((family + 1u < count) && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        family++;
    }
    queues.queueFamilyIndex = family;
    pools.queueFamilyIndex = family;
    must(vkCreateDevice(card, &made, NULL, &device), "vkCreateDevice");
    vkGetDeviceQueue(device, family, 0, &queue);
    must(vkCreateCommandPool(device, &pools, NULL, pool), "vkCreateCommandPool");
}

static VkShaderModule make_program(void)
{
    VkShaderModuleCreateInfo code = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof(ADD), .pCode = ADD};
    VkPushConstantRange where = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(VkDeviceAddress)};
    VkPipelineLayoutCreateInfo inputs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1,
        .pPushConstantRanges = &where};
    VkComputePipelineCreateInfo made = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main"}};
    VkShaderModule module;
    must(vkCreateShaderModule(device, &code, NULL, &module), "vkCreateShaderModule");
    must(vkCreatePipelineLayout(device, &inputs, NULL, &layout), "vkCreatePipelineLayout");
    made.stage.module = module;
    made.layout = layout;
    must(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &made, NULL, &program), "vkCreateComputePipelines");
    return module;
}

/* Records the work: add 1 to the number in `a`, and let the processor see it afterwards. */
static void record(const struct block *a)
{
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkMemoryBarrier seen = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    must(vkBeginCommandBuffer(commands, &begin), "vkBeginCommandBuffer");
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, program);
    vkCmdPushConstants(commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(a->address), &a->address);
    vkCmdDispatch(commands, 1, 1, 1);
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &seen, 0, NULL, 0, NULL);
    must(vkEndCommandBuffer(commands), "vkEndCommandBuffer");
}

/* Runs what was recorded and waits for its end. */
static VkResult run(void)
{
    VkSubmitInfo work = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &commands};
    VkResult result;
    must(vkResetFences(device, 1, &fence), "vkResetFences");
    result = vkQueueSubmit(queue, 1, &work, fence);
    return (result == VK_SUCCESS) ? vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000u) : result;
}

int main(int count, char **words)
{
    const char *how = (count > 1) ? words[1] : "";
    const int keep = !strcmp(how, "keep"), again = !strcmp(how, "record"), replace = !strcmp(how, "replace");
    VkApplicationInfo needs = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo start = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &needs};
    VkCommandBufferAllocateInfo one = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandBufferCount = 1,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY};
    VkFenceCreateInfo open = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkInstance instance;
    VkCommandPool pool;
    VkShaderModule module;
    VkResult result;
    struct block a, b, c = {0};
    int right;
    setvbuf(stdout, NULL, _IOLBF, 0);
    must(vkCreateInstance(&start, NULL, &instance), "vkCreateInstance");
    open_device(instance, &pool);
    a = make_block(4096);
    b = make_block(1 << 20);
    module = make_program();
    one.commandPool = pool;
    must(vkAllocateCommandBuffers(device, &one, &commands), "vkAllocateCommandBuffers");
    must(vkCreateFence(device, &open, NULL, &fence), "vkCreateFence");

    record(&a);
    printf("The program is recorded. It uses block A only.\n");
    result = run();
    printf("It runs:       %s, the number in block A is %u\n", in_words(result), a.seen[0]);
    if (!keep) {
        free_block(&b);
        printf("Block B is freed.\n");
    }
    if (replace) {
        c = make_block(1 << 20);
        printf("A new block is made.\n");
    }
    if (again) {
        record(&a);
        printf("The same program is recorded again.\n");
    }
    if (result == VK_SUCCESS) {
        result = run();
        printf("It runs again: %s, the number in block A is %u\n", in_words(result), a.seen[0]);
    }
    right = (result == VK_SUCCESS) && (a.seen[0] == 2u);

    vkDestroyFence(device, fence, NULL);
    vkDestroyCommandPool(device, pool, NULL);
    vkDestroyPipeline(device, program, NULL);
    vkDestroyPipelineLayout(device, layout, NULL);
    vkDestroyShaderModule(device, module, NULL);
    free_block(&a);
    if (keep) {
        free_block(&b);
    }
    if (replace) {
        free_block(&c);
    }
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return right ? 0 : 1;
}
