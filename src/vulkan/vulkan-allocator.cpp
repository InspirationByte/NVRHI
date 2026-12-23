/*
* Copyright (c) 2014-2021, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

#ifdef NVRHI_VULKAN_WITH_VMA
#define VMA_IMPLEMENTATION
#endif
#include "vulkan-backend.h"

namespace nvrhi::vulkan
{
    VulkanAllocator::~VulkanAllocator()
    {
#ifdef NVRHI_VULKAN_WITH_VMA
        vmaDestroyAllocator(m_VmaAllocator);
#endif
    }

    vk::Result VulkanAllocator::initialize()
    {
#ifdef NVRHI_VULKAN_WITH_VMA
        VmaVulkanFunctions functions{};
        functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
        functions.vkGetDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

        VmaAllocatorCreateInfo createInfo{};
        createInfo.flags = m_Context.extensions.buffer_device_address ? VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT : 0;
        createInfo.physicalDevice = m_Context.physicalDevice;
        createInfo.device = m_Context.device;
        createInfo.instance = m_Context.instance;
        createInfo.preferredLargeHeapBlockSize = 64ull * 1024 * 1024; // same as D3D12MA
        createInfo.pAllocationCallbacks = reinterpret_cast<const VkAllocationCallbacks*>(m_Context.allocationCallbacks);
        createInfo.pVulkanFunctions = &functions;
        createInfo.vulkanApiVersion = VK_API_VERSION_1_3;

        return vk::Result(vmaCreateAllocator(&createInfo, &m_VmaAllocator));
#else
        return vk::Result::eSuccess;
#endif
    }

#ifdef NVRHI_VULKAN_WITH_VMA
    static VmaAllocationCreateInfo getAllocationCreateInfo(vk::MemoryPropertyFlags memPropertyFlags)
    {
        VmaAllocationCreateInfo allocInfo{};
        allocInfo.flags = VMA_ALLOCATION_CREATE_STRATEGY_MIN_TIME_BIT;
        allocInfo.requiredFlags = VkMemoryPropertyFlags(memPropertyFlags);

        // A block can be mapped only once, so the buffers in it are mapped all the time
        if (memPropertyFlags & vk::MemoryPropertyFlagBits::eHostVisible)
            allocInfo.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT;

        return allocInfo;
    }
#endif

    static vk::MemoryPropertyFlags pickBufferMemoryProperties(const BufferDesc& d)
    {
        vk::MemoryPropertyFlags flags{};

        switch(d.cpuAccess)
        {
        case CpuAccessMode::None:
            flags = vk::MemoryPropertyFlagBits::eDeviceLocal;
            break;
        case CpuAccessMode::Read:
            flags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCached;
            break;
        case CpuAccessMode::Write:
            flags = vk::MemoryPropertyFlagBits::eHostVisible;
            break;
        }

        return flags;
    }

    vk::Result VulkanAllocator::allocateBufferMemory(Buffer *buffer, bool enableDeviceAddress) const
    {
        const bool enableMemoryExport = (buffer->desc.sharedResourceFlags & SharedResourceFlags::Shared) != 0;

#ifdef NVRHI_VULKAN_WITH_VMA
        // Shared resources need their own exportable memory
        if (!enableMemoryExport)
        {
            const VmaAllocationCreateInfo createInfo = getAllocationCreateInfo(pickBufferMemoryProperties(buffer->desc));
            VmaAllocationInfo allocationInfo{};
            vk::Result vmaRes = vk::Result(vmaAllocateMemoryForBuffer(m_VmaAllocator, buffer->buffer, &createInfo, &buffer->allocation, &allocationInfo));
            CHECK_VK_RETURN(vmaRes)

            buffer->mappedMemory = allocationInfo.pMappedData;

            return vk::Result(vmaBindBufferMemory(m_VmaAllocator, buffer->allocation, buffer->buffer));
        }
#endif

        // figure out memory requirements
        vk::MemoryRequirements memRequirements;
        m_Context.device.getBufferMemoryRequirements(buffer->buffer, &memRequirements);

        // allocate memory
        const vk::Result res = allocateMemory(buffer, memRequirements, pickBufferMemoryProperties(buffer->desc), enableDeviceAddress, enableMemoryExport, nullptr, buffer->buffer);
        CHECK_VK_RETURN(res)

        m_Context.device.bindBufferMemory(buffer->buffer, buffer->memory, 0);

        return vk::Result::eSuccess;
    }

    void VulkanAllocator::freeBufferMemory(Buffer *buffer) const
    {
        freeMemory(buffer);
    }

    vk::Result VulkanAllocator::allocateTextureMemory(Texture *texture) const
    {
        const vk::MemoryPropertyFlags memProperties = vk::MemoryPropertyFlagBits::eDeviceLocal;
        const bool enableMemoryExport = (texture->desc.sharedResourceFlags & SharedResourceFlags::Shared) != 0;

#ifdef NVRHI_VULKAN_WITH_VMA
        // Shared resources need their own exportable memory
        if (!enableMemoryExport)
        {
            const VmaAllocationCreateInfo createInfo = getAllocationCreateInfo(memProperties);
            vk::Result vmaRes = vk::Result(vmaAllocateMemoryForImage(m_VmaAllocator, texture->image, &createInfo, &texture->allocation, nullptr));
            CHECK_VK_RETURN(vmaRes)

            return vk::Result(vmaBindImageMemory(m_VmaAllocator, texture->allocation, texture->image));
        }
#endif

        // grab the image memory requirements
        vk::MemoryRequirements memRequirements;
        m_Context.device.getImageMemoryRequirements(texture->image, &memRequirements);

        // allocate memory
        const bool enableDeviceAddress = false;
        const vk::Result res = allocateMemory(texture, memRequirements, memProperties, enableDeviceAddress, enableMemoryExport, texture->image, nullptr);
        CHECK_VK_RETURN(res)

        m_Context.device.bindImageMemory(texture->image, texture->memory, 0);

        return vk::Result::eSuccess;
    }

    void VulkanAllocator::freeTextureMemory(Texture *texture) const
    {
        freeMemory(texture);
    }

    vk::Result VulkanAllocator::allocateMemory(MemoryResource *res,
                                               vk::MemoryRequirements memRequirements,
                                               vk::MemoryPropertyFlags memPropertyFlags,
                                                bool enableDeviceAddress,
                                                bool enableExportMemory,
                                                VkImage dedicatedImage,
                                                VkBuffer dedicatedBuffer) const
    {
        res->managed = true;

        // find a memory space that satisfies the requirements
        vk::PhysicalDeviceMemoryProperties memProperties;
        m_Context.physicalDevice.getMemoryProperties(&memProperties);

        uint32_t memTypeIndex;
        for(memTypeIndex = 0; memTypeIndex < memProperties.memoryTypeCount; memTypeIndex++)
        {
            if ((memRequirements.memoryTypeBits & (1 << memTypeIndex)) &&
                ((memProperties.memoryTypes[memTypeIndex].propertyFlags & memPropertyFlags) == memPropertyFlags))
            {
                break;
            }
        }

        if (memTypeIndex == memProperties.memoryTypeCount)
        {
            // xxxnsubtil: this is incorrect; need better error reporting
            return vk::Result::eErrorOutOfDeviceMemory;
        }

        // allocate memory
        auto allocFlags = vk::MemoryAllocateFlagsInfo();
        if (enableDeviceAddress)
            allocFlags.flags |= vk::MemoryAllocateFlagBits::eDeviceAddress;
        const void* pNext = &allocFlags;

        auto dedicatedAllocation = vk::MemoryDedicatedAllocateInfo()
            .setImage(dedicatedImage)
            .setBuffer(dedicatedBuffer)
            .setPNext(pNext);

        if (dedicatedImage || dedicatedBuffer)
        {
            // Append the VkMemoryDedicatedAllocateInfo structure to the chain
            pNext = &dedicatedAllocation;
        }

#ifdef _WIN32
        const auto handleType = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueWin32;
#else
        const auto handleType = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd;
#endif
        auto exportInfo = vk::ExportMemoryAllocateInfo()
            .setHandleTypes(handleType)
            .setPNext(pNext);

        if(enableExportMemory)
        {
            // Append the VkExportMemoryAllocateInfo structure to the chain
            pNext = &exportInfo;
        }

        auto allocInfo = vk::MemoryAllocateInfo()
                            .setAllocationSize(memRequirements.size)
                            .setMemoryTypeIndex(memTypeIndex)
                            .setPNext(pNext);

        return m_Context.device.allocateMemory(&allocInfo, m_Context.allocationCallbacks, &res->memory);
    }

    void VulkanAllocator::freeMemory(MemoryResource *res) const
    {
        assert(res->managed);

#ifdef NVRHI_VULKAN_WITH_VMA
        if (res->allocation)
        {
            vmaFreeMemory(m_VmaAllocator, res->allocation);
            res->allocation = nullptr;
            return;
        }
#endif

        if (!res->memory)
            return;

        m_Context.device.freeMemory(res->memory, m_Context.allocationCallbacks);
        res->memory = vk::DeviceMemory(nullptr);
    }

} // namespace nvrhi::vulkan
