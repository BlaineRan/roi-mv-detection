
try:
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        stream.codec_context.options['flags2'] = '+export_mvs'
        
        total_frames = stream.frames
        
        # 直接用tqdm包装解码器
        for frame in tqdm(container.decode(stream), total=total_frames, desc="Extracting MVs"):
            mv_data = frame.side_data.get('MOTION_VECTORS')
            if not mv_data:
                continue
            
            canvas = np.zeros((frame.height, frame.width, 3), dtype=np.uint8)
            for mv in mv_data:
                try:
                    pt1, pt2 = (mv.src_x, mv.src_y), (mv.dst_x, mv.dst_y)
                    cv2.arrowedLine(canvas, pt1, pt2, line_color, 1, cv2.LINE_AA, tipLength=0.2)
                except (OverflowError, ValueError):
                    pass
                    
            output_filename = os.path.join(output_folder, f"{frame.pts:08d}.png") # 使用pts确保文件名唯一
            cv2.imwrite(output_filename, canvas)

    print(f"✅ 提取完成！图像已保存到 '{output_folder}'。")
except Exception as e:
    print(f"❌ 提取运动矢量时发生错误: {e}")