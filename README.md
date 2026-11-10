# editor-bake

아키스케치 웹 에디터의 bake 기능. 에디터에서 bake 버튼을 누르면 high / low 모드 중 하나로 가구를 보여준다.

- high: 재질별 PBR 텍스처(1K)에 AO를 BaseColor에 곱해 구운 결과
- low: Render_Studio.blend(방향성 없는 스튜디오 조명)에서 구운 조명 아틀라스

## 목표 구조

- 모든 업로드 포맷(SKP, MAX, ZIP glTF/OBJ, GLB, M3D, BLEND, 이펙터 수정본)이 같은 결과물을 만든다.
- blend가 아닌 입력은 업로드 때 만든 glTF(`RENDER/{ts}/{id}.gltf`)를 bake 입력으로 쓴다. blend는 원본 blend를 쓴다.
- 결과는 파일 하나: gltf_low 형상에 UV 2채널.
  - `TEXCOORD_0`: high 재질별 PBR 텍스처
  - `TEXCOORD_1`: low 조명 아틀라스
- 업로드 때 생성해 S3 가구 저장소의 bake 폴더에 저장한다. 없으면 bake 버튼을 누를 때 만들어 저장한다.

## low 형상·해상도 규칙

- 원본 10,000면 미만: 25%, 최대 8,000면, 1K
- 원본 10,000면 이상: 50%, 8,000~20,000면, 2K

## 현재 상태

로컬 테스트 단계. bake 코드는 render-package-fast `feat/bake-high-low` 브랜치에서 작업 중이다.
