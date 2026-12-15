#请遵守fast_calib开源证书，仅供学术探讨<br>

#fast_calib<br>

#启动<br>
    - ros2 launch fast_calib_multi calib_by_bag.launch.py<br>

#数据<br>
    - 标定样本放在data文件夹中<br>
    - 标定过程的结果自动保存在output中，外参文件名为calib_result_multi.txt<br>

#注意<br>
    - 多样本输入时请参考bag_params.yaml，每个参数的数量和顺序注意严格一一对应<br>
    - dist_mins，dist_maxs，intensity_mins为出于程序设计考虑增加的参数，无特殊情况可以不作修改直接使用默认值<br>
    - 三个参数配置分别表示标定板距离套件的最小距离，最大距离，反射强度过滤阈值（因为不同距离下标定板点云的反射强度可能会有差距）<br>
